"""Model loading: causal generators (Self-Forcing 1.3B, Krea 14B), VAE, T5."""
import contextlib
import time
from pathlib import Path

import torch

from . import env


def _strip(sd):
    """Return the CausalWanModel state dict from a WanDiffusionWrapper-style one."""
    out = {}
    for k, v in sd.items():
        k = k.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", "")
        k = k.replace("_orig_mod.", "")
        if k.startswith("model."):
            out[k[len("model."):]] = v
    if not out:
        raise RuntimeError("no 'model.*' keys found in checkpoint")
    return out


def _arch_from_sd(sd):
    dim = sd["patch_embedding.weight"].shape[0]
    ffn_dim = sd["blocks.0.ffn.0.weight"].shape[0]
    num_layers = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks."))
    cross_attn_norm = "blocks.0.norm3.weight" in sd
    text_dim = sd["text_embedding.0.weight"].shape[1]
    return dict(model_type="t2v", patch_size=(1, 2, 2), text_len=512, in_dim=16, dim=dim,
                ffn_dim=ffn_dim, freq_dim=256, text_dim=text_dim, out_dim=16,
                num_heads=dim // 128, num_layers=num_layers, local_attn_size=-1, sink_size=0,
                qk_norm=True, cross_attn_norm=cross_attn_norm, eps=1e-6)


def build_from_state_dict(sd, device, dtype=torch.bfloat16, fuse_qkv=True):
    env.setup()
    from wan.modules.causal_model import CausalWanModel
    arch = _arch_from_sd(sd)
    with torch.device("meta"):
        model = CausalWanModel(**arch)
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    sd.clear()  # drop extra references so fused-away q/k/v weights can be freed
    if missing or unexpected:
        raise RuntimeError(f"state dict mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    model = model.to(device=device, dtype=dtype).eval().requires_grad_(False)
    left = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    if left:
        raise RuntimeError(f"tensors left on meta after loading: {left[:5]}")
    # RoPE table is a plain attribute (not a buffer); it was built on meta -> rebuild
    from wan.modules.model import rope_params
    d = arch["dim"] // arch["num_heads"]
    model.freqs = torch.cat([rope_params(1024, d - 4 * (d // 6)),
                             rope_params(1024, 2 * (d // 6)),
                             rope_params(1024, 2 * (d // 6))], dim=1).to(device)
    model.block_mask = None
    for blk in model.blocks:
        blk.self_attn.local_attn_size = -1
        blk.self_attn.max_attention_size = 32760
        if fuse_qkv:
            sa = blk.self_attn
            sa.fuse_projections()
            # Krea keeps the unfused q/k/v Linear modules alive after fusing (6.3 GB extra
            # on the 14B); the fused path never touches them, so drop them.
            sa.q = None
            sa.k = None
            sa.v = None
    model.arch = arch
    return model


def load_generator(which: str, device, dtype=torch.bfloat16, ckpt=None):
    """which: 'sf13' (Self-Forcing 1.3B DMD, EMA weights) or 'krea14'."""
    env.setup()
    t0 = time.time()
    if which == "sf13":
        path = Path(ckpt or env.SF_CKPT)
        raw = torch.load(path, map_location="cpu", weights_only=False)
        key = "generator_ema" if "generator_ema" in raw else "generator"
        sd = _strip(raw[key])
        print(f"[load] {path.name} [{key}]")
    elif which == "krea14":
        from safetensors.torch import load_file
        path = Path(ckpt or env.KREA_CKPT)
        sd = _strip(load_file(str(path), device=str(device)))  # straight to GPU, no 28 GB CPU copy
        print(f"[load] {path.name}")
    else:
        raise ValueError(which)
    model = build_from_state_dict(sd, device, dtype)
    del sd
    n = sum(p.numel() for p in model.parameters())
    print(f"[load] {which}: {n/1e9:.2f}B params, arch dim={model.arch['dim']} layers={model.arch['num_layers']} "
          f"({time.time()-t0:.0f}s)")
    return model


def make_scheduler(shift=5.0):
    env.setup()
    from utils.scheduler import FlowMatchScheduler
    s = FlowMatchScheduler(shift=shift, sigma_min=0.0, extra_one_step=True)
    s.set_timesteps(1000, training=True)
    return s


class VAE:
    """Krea's streaming VAE: fp16 decoder with feature cache (1 latent -> 4 frames,
    first latent -> 1 frame) and the matching encoder (used for first-frame re-encode)."""

    def __init__(self, device, need_encoder=True):
        env.setup()
        from wan.modules.vae import WanVAE
        from demo_utils.vae_block3 import VAEEncoderWrapper, VAEDecoderWrapper
        path = env.WAN13_DIR / "Wan2.1_VAE.pth"
        self.device = device
        self.encoder = None
        if need_encoder:
            vae = WanVAE(vae_pth=str(path), dtype=torch.float16, device=device)
            self.encoder = VAEEncoderWrapper(vae).eval().to(device=device, dtype=torch.float16).requires_grad_(False)
            del vae
        dec = VAEDecoderWrapper()
        sd = torch.load(path, map_location="cpu")
        sd = {k: v for k, v in sd.items() if "decoder." in k or "conv2" in k}
        dec.load_state_dict(sd, strict=False)
        self.decoder = dec.eval().to(device=device, dtype=torch.float16).requires_grad_(False)
    
    def _on_device(self):
        import contextlib
        return torch.cuda.device(self.device) if self.device.type == "cuda" else contextlib.nullcontext()

    def new_decode_cache(self):
        return [None] * 55

    @torch.no_grad()
    def decode(self, latents, cache):
        """latents [1,F,16,h,w] -> pixels [1,T,3,H,W] in [-1,1] (fp16), new cache."""
        with self._on_device():
            pixels, cache = self.decoder(latents.to(self.device, torch.float16), *cache)
        return pixels, list(cache)

    @torch.no_grad()
    def encode_image(self, pixel):
        """pixel [3,H,W] in [-1,1] -> image latent [1,1,16,h,w] (as Krea's re-encode)."""
        x = pixel.to(self.device, torch.float16)[None, :, None]  # [1,3,1,H,W]
        with self._on_device():
            mu, _ = self.encoder(x, [None] * 55, stream=False)
        return mu.transpose(1, 2)  # [1,1,16,h,w]


class TAEDecoder:
    """Tiny Wan-2.1 decoder (TAEW2.1, ~11M params) in streaming mode.  Same frame layout as the
    Wan VAE (first latent -> 1 frame, later latents -> 4), much cheaper but approximate; used only
    for the draft stream, whose pixels are needed just for the 14B first-frame re-encode."""

    def __init__(self, device, ckpt=None):
        env.setup()
        from .taehv import TAEHV
        path = Path(ckpt or env.TAE_CKPT)
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: wget -P {path.parent} "
                                    "https://github.com/madebyollin/taehv/raw/main/taew2_1.pth")
        self.device = device
        self.model = TAEHV(str(path)).to(device=device, dtype=torch.float16).eval().requires_grad_(False)

    def new_decode_cache(self):
        from .taehv import StreamingTAEHV
        return StreamingTAEHV(self.model)

    @torch.no_grad()
    def decode(self, latents, cache):
        """latents [1,F,16,h,w] -> pixels [1,T,3,H,W] in [-1,1]; `cache` is the StreamingTAEHV state."""
        ctx = torch.cuda.device(self.device) if self.device.type == "cuda" else contextlib.nullcontext()
        with ctx:
            frames = []
            f = cache.decode(latents.to(self.device, next(self.model.parameters()).dtype))
            while f is not None:
                frames.append(f)
                f = cache.decode()
        px = torch.cat(frames, 1).float() * 2 - 1
        return px, cache


class TextEncoder:
    """UMT5-XXL encoder from the official Wan2.1-T2V-1.3B folder (bf16, as both
    Self-Forcing and Krea run it)."""

    def __init__(self, device):
        env.setup()
        from wan.modules.t5 import umt5_xxl
        from wan.modules.tokenizers import HuggingfaceTokenizer
        self.device = device
        enc = umt5_xxl(encoder_only=True, return_tokenizer=False, dtype=torch.float32, device=torch.device("cpu"))
        enc.load_state_dict(torch.load(env.WAN13_DIR / "models_t5_umt5-xxl-enc-bf16.pth", map_location="cpu",
                                       weights_only=False))
        self.enc = enc.eval().requires_grad_(False).to(device=device, dtype=torch.bfloat16)
        self.tok = HuggingfaceTokenizer(name=str(env.WAN13_DIR / "google" / "umt5-xxl") + "/", seq_len=512,
                                        clean="whitespace")

    @torch.no_grad()
    def __call__(self, prompts):
        ids, mask = self.tok(prompts, return_mask=True, add_special_tokens=True)
        ids, mask = ids.to(self.device), mask.to(self.device)
        seq_lens = mask.gt(0).sum(dim=1).long()
        ctx = self.enc(ids, mask)
        for u, v in zip(ctx, seq_lens):
            u[v:] = 0.0
        return ctx  # [B,512,4096] bf16
