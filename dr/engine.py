"""SliceEngine: explicit KV-cache control for a causal Wan generator.

Uses the model's own KV-cache code path (Self-Forcing / Krea `CausalWanSelfAttention`
with kv_cache and no block mask).  Before every forward at position `p` the cache
is truncated to `p` frames, so a forward at `p` always attends to cache[0:p) plus
its own block and writes its K/V to [p, p+F).  This reproduces both schemes:

  * Self-Forcing native: denoise block i at p=3i, then re-run it at t=0 to write
    clean K/V ("context rerun").
  * Krea KV recomputation: each block, rebuild the cache from the context latents
    at t=0 (positions 0..), then denoise the new block after them.  Krea does
    this with a block-causal flex-attention pass; with 3-frame blocks aligned to
    slices, prefilling block by block through the cache path is the same
    computation.

Positions are frames of 1560 tokens (480x832 -> 60x104 latent -> 30x52 patches).
"""
import hashlib
from collections import Counter
import contextlib
import torch

FS = 1560


def stable_seed(*key):
    h = hashlib.sha256(repr(key).encode()).hexdigest()
    return int(h[:15], 16)


def randn_like_key(shape, device, dtype, *key):
    g = torch.Generator(device=device)
    g.manual_seed(stable_seed(*key))
    return torch.randn(shape, generator=g, device=device, dtype=dtype)


class SliceEngine:
    def __init__(self, model, scheduler, max_frames, name="eng", device=None):
        self.model = model
        self.sched = scheduler
        self.name = name
        arch = model.arch
        self.L = arch["num_layers"]
        self.H = arch["num_heads"]
        self.Dh = arch["dim"] // arch["num_heads"]
        self.device = device or next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.max_frames = max_frames
        shape = (1, max_frames * FS, self.H, self.Dh)
        self.kv = [dict(k=torch.zeros(shape, dtype=self.dtype, device=self.device),
                        v=torch.zeros(shape, dtype=self.dtype, device=self.device),
                        global_end_index=0, local_end_index=0) for _ in range(self.L)]
        self.xkv = [dict(k=None, v=None, is_init=False) for _ in range(self.L)]
        self.cond = None
        self.n = 0
        self.count = Counter()
        self.sched.timesteps = self.sched.timesteps.to(self.device)
        self.sched.sigmas = self.sched.sigmas.to(self.device)
        self._ts64 = self.sched.timesteps.double()
        self._sig64 = self.sched.sigmas.double()

    # ------------------------------------------------------------------ cache
    def kv_bytes(self):
        return sum(c["k"].numel() * c["k"].element_size() * 2 for c in self.kv)

    def set_prompt(self, cond):
        self.cond = cond.to(device=self.device, dtype=self.dtype)
        for x in self.xkv:
            x["is_init"] = False
            x["k"] = None
            x["v"] = None

    def truncate(self, n_frames):
        assert 0 <= n_frames <= self.max_frames
        for c in self.kv:
            c["global_end_index"] = n_frames * FS
            c["local_end_index"] = n_frames * FS
        self.n = n_frames

    # --------------------------------------------------------------- forward
    def sigma_of(self, t):
        t = torch.as_tensor(t, dtype=torch.float64, device=self.device).reshape(-1)
        idx = torch.argmin((self._ts64[None, :] - t[:, None]).abs(), dim=1)
        return self._sig64[idx]

    @torch.no_grad()
    def forward(self, x, t, start, kind="denoise"):
        """x: [1,F,16,h,w]; t: scalar or list of per-frame timesteps; writes K/V at [start,start+F).
        Returns the x0 prediction [1,F,16,h,w]."""
        assert self.cond is not None, "set_prompt first"
        F = x.shape[1]
        assert start + F <= self.max_frames, f"{self.name}: cache too small ({start}+{F}>{self.max_frames})"
        assert start <= self.n, f"{self.name}: gap in cache (start={start}, cached={self.n})"
        self.truncate(start)
        if isinstance(t, (list, tuple)):
            ts = torch.tensor([list(map(float, t))], device=self.device, dtype=torch.float32)
        else:
            ts = torch.full((1, F), float(t), device=self.device, dtype=torch.float32)
        x = x.to(device=self.device, dtype=self.dtype)
        with torch.cuda.device(self.device) if self.device.type == "cuda" else contextlib.nullcontext():
            flow = self.model(x.permute(0, 2, 1, 3, 4), t=ts, context=self.cond, seq_len=32760,
                          kv_cache=self.kv, crossattn_cache=self.xkv,
                          current_start=start * FS, cache_start=None)
        flow = flow.permute(0, 2, 1, 3, 4)
        sig = self.sigma_of(ts.flatten()).reshape(1, F, 1, 1, 1)
        x0 = (x.double() - sig * flow.double()).to(self.dtype)
        self.n = start + F
        self.count[kind] += 1
        return x0

    def prefill(self, frames, start):
        """Write clean (t=0) K/V of context latents at [start, start+F)."""
        self.forward(frames, 0.0, start, kind="prefill")

    def add_noise(self, x0, noise, t):
        """t: scalar, or a per-frame list of timesteps (len F)"""
        F = x0.shape[1]
        if isinstance(t, (list, tuple)):
            assert len(t) == F, (len(t), F)
            tt = torch.tensor([float(u) for u in t], device=self.device)
        else:
            tt = torch.full((F,), float(t), device=self.device)
        return self.sched.add_noise(x0.flatten(0, 1), noise.flatten(0, 1).to(x0.dtype), tt).unflatten(0, x0.shape[:2])

    @torch.no_grad()
    def denoise(self, x, schedule, start, step_key):
        """Few-step sampling from x (already at schedule[0]); between steps the x0
        prediction is re-noised to the next timestep (Self-Forcing / Krea loop)."""
        g = torch.Generator(device=self.device)
        g.manual_seed(stable_seed(*step_key))
        for i, t in enumerate(schedule):
            x0 = self.forward(x, t, start)
            if i < len(schedule) - 1:
                eps = torch.randn(x0.shape, generator=g, device=self.device, dtype=self.dtype)
                x = self.add_noise(x0, eps, schedule[i + 1])
        return x0

    # ---------------------------------------------------- skip-mode support
    def _rerotate(self, k, delta):
        """Shift RoPE temporal position of cached (already rotated) keys by delta frames."""
        c = self.Dh // 2
        tdim = c - 2 * (c // 3)
        rot = self.model.freqs[abs(delta), :tdim].to(device=k.device, dtype=torch.complex64)
        if delta < 0:
            rot = rot.conj()
        kc = torch.view_as_complex(k.float().reshape(*k.shape[:-1], c, 2).contiguous())
        kc[..., :tdim] = kc[..., :tdim] * rot
        return torch.view_as_real(kc).reshape(k.shape).to(k.dtype)

    @torch.no_grad()
    def move_block(self, src, dst, F=3):
        """Reuse the K/V a block left behind in its last denoising forward as context
        K/V at another position (Ultra-Flash-style 'skip the cache-write forward')."""
        assert src + F <= self.n
        if src != dst:
            for c in self.kv:
                k = c["k"][:, src * FS:(src + F) * FS].clone()
                v = c["v"][:, src * FS:(src + F) * FS].clone()
                c["k"][:, dst * FS:(dst + F) * FS] = self._rerotate(k, dst - src)
                c["v"][:, dst * FS:(dst + F) * FS] = v
        self.truncate(dst + F)
        self.count["move"] += 1
