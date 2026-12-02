"""CPU logic test with a tiny random CausalWanModel (2 layers, head_dim 128) and a
mock VAE.  Checks the plumbing, not the image quality:

  1. loader arch inference + qkv fusion works on a WanDiffusionWrapper-style dict
  2. RoPE re-rotation used by skip mode equals applying RoPE at the new position
  3. refine at t*=1000 with reused noise == the 1.3B baseline (exact path test)
  4. every draft/refine mode runs and does the expected number of forwards
  5. first-frame re-encode picks pixel 12*s of the right stream

  KREA_DIR=/path/to/krea_rt python tests/test_cpu_tiny.py
"""
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dr import env  # noqa: E402

env.setup("sdpa")
from wan.modules.causal_model import CausalWanModel, causal_rope_apply  # noqa: E402
from dr.engine import SliceEngine, FS  # noqa: E402
from dr.loaders import build_from_state_dict, make_scheduler, _strip  # noqa: E402
from dr.sim import Runner  # noqa: E402
from dr.variants import parse  # noqa: E402

torch.manual_seed(0)
DEV = torch.device("cpu")
DT = torch.bfloat16  # Krea SDPA path casts attention to bf16; match it


def tiny_model(seed):
    torch.manual_seed(seed)
    m = CausalWanModel(model_type="t2v", dim=256, ffn_dim=512, text_dim=64, num_heads=2, num_layers=2,
                       cross_attn_norm=True)
    # random (non-zero) head so outputs depend on inputs
    for p in m.parameters():
        if p.dim() > 1:
            torch.nn.init.normal_(p, std=0.02)
    sd = {"model." + k: v for k, v in m.state_dict().items()}
    return build_from_state_dict(_strip(sd), DEV, DT, fuse_qkv=True)


class MockVAE:
    """decode: first latent -> 1 frame, others -> 4 frames; pixel value encodes the global
    latent index so the re-encode test can check which frame was picked."""
    device = DEV

    def __init__(self):
        self.encoded = []

    def new_decode_cache(self):
        return [0]

    def decode(self, lat, cache):
        n0 = cache[0]
        frames = []
        for j in range(lat.shape[1]):
            g = n0 + j
            reps = 1 if g == 0 else 4
            for r in range(reps):
                frames.append(torch.full((3, 8, 8), float(g) + r / 10))
        return torch.stack(frames)[None], [n0 + lat.shape[1]]

    def encode_image(self, px):
        self.encoded.append(float(px[0, 0, 0]))
        return torch.full((1, 1, 16, 60, 104), 0.1)


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        raise SystemExit(1)


def main():
    t0 = time.time()
    m13, m14 = tiny_model(1), tiny_model(2)
    check(m13.arch["num_heads"] == 2 and m13.arch["cross_attn_norm"], "arch inferred from state dict")
    e13 = SliceEngine(m13, make_scheduler(), 21, "sf13", DEV)
    e14 = SliceEngine(m14, make_scheduler(), 9, "krea14", DEV)
    vae = MockVAE()
    cond = torch.randn(1, 512, 64)
    r = Runner(e13, e14, vae)

    # 2. RoPE re-rotation
    k = torch.randn(1, 3 * FS, 2, 128)
    grid = torch.tensor([[3, 30, 52]])
    a = causal_rope_apply(k, grid, m13.freqs, start_frame=6)
    b = causal_rope_apply(k, grid, m13.freqs, start_frame=3)
    err = (e13._rerotate(a, -3) - b).abs().max().item()
    check(err < 1e-4, f"rope re-rotation 6->3 matches direct rope (max err {err:.1e})")

    # 3. exact path test
    n = 4
    base = r.run(parse("base13"), cond, n, 0, decode=False)["R"]
    from dr.sim import Variant
    ex = r.run(Variant("x", "refine13", t_star=1000, exact_test=True), cond, n, 0, decode=False)["R"]
    check(torch.equal(base, ex), "refine at t*=1000 with reused noise reproduces base13 exactly")
    ex2 = r.run(Variant("x", "refine13", t_star=625), cond, n, 0, decode=False)
    rel = [s["rel_l2"] for s in ex2["slice_stats"]]
    check(all(x > 0 for x in rel), f"refine at t*=625 changes the draft (rel {sum(rel)/len(rel):.3f})")

    # 4. modes + forward counts (n slices, polish on)
    def counts(name, n=n):
        res = r.run(parse(name), cond, n, 0)
        return res, res["forwards"]

    res, f = counts("dr_B_t625")
    # 14B: slice0 = 2 denoise (625, 0); slices>=1: 1 prefill + 2 denoise
    check(f["e14"] == {"denoise": 2 * n, "prefill": n - 1}, f"dr_B_t625 14B forwards {f['e14']}")
    # 1.3B: 4 denoise per slice; prefill: slice1 ->1 (D0), slices>=2 -> 2
    check(f["e13"] == {"denoise": 4 * n, "prefill": 1 + 2 * (n - 2)}, f"dr_B_t625 1.3B forwards {f['e13']}")
    check(res["video"].shape[0] == 9 + 12 * (n - 1), f"decoded frames {res['video'].shape[0]} = 9+12(n-1)")
    check(res["n_reencode"] == n - 2, f"14B context re-encodes for slices>=2 ({res['n_reencode']})")
    # re-encoded pixel for refine slice i uses R stream pixel 12*(i-1) -> latent index 3*(i-1), last rep (.3)
    exp = [3 * (i - 1) + 0.3 for i in range(2, n)]
    check(len(vae.encoded) == len(exp) and all(abs(x - y) < 0.01 for x, y in zip(vae.encoded, exp)),
          f"re-encode picks last pixel of latent 3s: {vae.encoded}")
    vae.encoded.clear()

    _, f = counts("dr_C_t833_nopol")
    check(f["e14"] == {"denoise": 2 * n, "prefill": n - 1}, f"dr_C_t833_nopol 14B forwards {f['e14']}")
    check(f["e13"] == {"denoise": 4 * n, "prefill": n - 1}, f"dr_C_t833_nopol 1.3B forwards {f['e13']}")
    _, f = counts("dr_A_t937")
    check(f["e14"] == {"denoise": 4 * n, "prefill": n - 1}, f"dr_A_t937 14B forwards {f['e14']}")
    _, f = counts("dr_B_t625_anc")
    # anchor: slice0 = 5 denoise + 1 prefill (anchor); slice1: no ctx; slices>=2: 1 prefill
    check(f["e14"] == {"denoise": 5 + 2 * (n - 1), "prefill": 1 + (n - 2)}, f"dr_B_t625_anc 14B forwards {f['e14']}")
    check(f["e13"] == {"denoise": 4 * (n - 1), "prefill": 1 + 0 + 2 * (n - 2) - 1},
          f"dr_B_t625_anc 1.3B forwards {f['e13']}")
    _, f = counts("dr_B_t625_anc_skip")
    check(f["e14"].get("prefill", 0) == 1 and f["e14"]["move"] == n - 2,
          f"dr_B_t625_anc_skip: only the anchor prefill, moves for slices>=2 {f['e14']}")
    _, f = counts("dr_B_t625_raw_skip")
    check(f["e14"].get("prefill", 0) == 0 and f["e14"]["move"] == n - 1, f"dr_B_t625_raw_skip {f['e14']}")
    _, f = counts("dr_A2_t625")
    _, f = counts("dr_C2_t625_ff13re")
    _, f = counts("base14")
    check(f["e14"] == {"denoise": 5 * n, "prefill": n - 1}, f"base14 (Krea native) forwards {f['e14']}")
    _, f = counts("base14_anc_nopol")
    _, f = counts("base13_native", n=4)
    check(f["e13"] == {"denoise": 16, "prefill": 4}, f"base13_native forwards {f['e13']}")
    # reverse split: 14B does k high-noise steps, 1.3B finishes (4-k); no polish
    _, f = counts("rv_C_k1")
    check(f["e14"] == {"denoise": n, "prefill": n - 1} and f["e13"] == {"denoise": 3 * n, "prefill": n - 1},
          f"rv_C_k1 forwards {f}")
    res, f = counts("rv_B_k2")
    check(f["e14"] == {"denoise": 2 * n, "prefill": 1 + 2 * (n - 2)} and f["e13"] == {"denoise": 2 * n, "prefill": n - 1},
          f"rv_B_k2 forwards {f}")
    check(res["n_reencode"] == n - 3, f"rv_B re-encodes from slice 3 on (first ctx R_{{i-2}}): {res['n_reencode']}")
    res, f = counts("rv_C_k1")
    check(res["n_reencode"] == 0, "rv_C never re-encodes (context is the undecoded 14B x0)")
    _, f = counts("rv_A_k2")
    check(f["e14"] == {"denoise": 2 * n, "prefill": n - 1}, f"rv_A_k2 forwards {f}")
    # 14B drafts in k steps with its own cache, 1.3B refines with its own
    res, f = counts("d14_k1")
    check(f["e14"] == {"denoise": n, "prefill": n - 1} and f["e13"] == {} and res["n_reencode"] == 0
          and all(s["rel_l2"] == 0 for s in res["slice_stats"]), f"d14_k1 (no refine) {f}")
    res, f = counts("d14_k1_r625")
    check(f["e14"] == {"denoise": n, "prefill": n - 1} and f["e13"] == {"denoise": n, "prefill": n - 1},
          f"d14_k1_r625 {f}")
    base_R = res["R"]
    res, f = counts("d14_k2_r625_cn833")
    check(f["e14"] == {"denoise": 2 * n, "prefill": n - 1}, f"d14_k2_r625_cn833 {f}")
    res2 = r.run(parse("d14_k1_r625_cn833"), cond, n, 0)
    check(not torch.equal(res2["R"], base_R) and torch.equal(res2["R"][:, :3], base_R[:, :3]),
          "noisy 14B cache changes slices >=1 only")
    res, f = counts("d14_k1_r833_A")
    check(f["e13"] == {"denoise": 2 * n, "prefill": n - 1} and res["n_reencode"] == n - 2,
          f"d14 A: 14B context = refined R, re-encoded from slice 2 ({res['n_reencode']})")
    res, f = counts("d14_k2_r625_re")
    check(res["n_reencode"] == n - 2, f"d14 _re: 14B own-draft context re-encoded from slice 2 ({res['n_reencode']})")
    res, f = counts("d14_k2_r400_re_ff13re_sn")
    check(f["e13"] == {"denoise": n, "prefill": n - 1} and res["n_reencode"] == 2 * (n - 2),
          f"d14 r400 (1 step off-grid), both contexts re-encoded: {f} reencode={res['n_reencode']}")
    a = r.run(parse("d14_k2_r400_re_ff13re"), cond, n, 0, decode=False)["R"]
    b = r.run(parse("d14_k2_r400_re_ff13re_sn"), cond, n, 0, decode=False)["R"]
    check(torch.equal(a[:, :3], b[:, :3]) and not torch.equal(a, b), "_sn: same slice 0, different later slices")
    res, f = counts("d14_k2_r625_re_ff13re_kvr")
    check(f["e14"] == {"denoise": 2 * n, "prefill1": n - 1, "move": n - 1} and res["n_reencode"] == 2 * (n - 2),
          f"d14 _kvr: 1-frame recompute + K/V move per slice, no full write {f}")
    full = r.run(parse("d14_k2_r625_re_ff13re"), cond, n, 0, decode=False)["R"]
    kvr = r.run(parse("d14_k2_r625_re_ff13re_kvr"), cond, n, 0, decode=False)["R"]
    check(torch.equal(full[:, :3], kvr[:, :3]) and not torch.equal(full, kvr), "_kvr: same slice 0, later slices differ")
    res, f = counts("d14_k2_r625_s300_re_ff13re")
    check(f["e13"] == {"denoise": 2 * n, "prefill": n - 1}, f"d14 _s300: 1.3B does 625 then 300 {f['e13']}")
    try:
        parse("d14_k2_r625_s700")
        check(False, "_s above t* should be rejected")
    except AssertionError:
        check(True, "_s timesteps must decrease")
    a = r.run(parse("d14_k2_h833_r625_re_ff13re"), cond, n, 0, decode=False)
    b = r.run(parse("d14_k2_r625_re_ff13re"), cond, n, 0, decode=False)
    check(a["forwards"]["e14"] == b["forwards"]["e14"] and not torch.equal(a["D"], b["D"]),
          "_h833: same 14B forward count, different draft (2nd step at 833)")
    try:
        parse("d14_k2_h833_r833")
        check(False, "refine at/above the 14B's last step should be rejected")
    except AssertionError:
        check(True, "_h: refine must start below the 14B's last step")
    a = r.run(parse("d14_k2_h833_r625_fn833_re_ff13re"), cond, n, 0, decode=False)
    b = r.run(parse("d14_k2_h833_r625_re_ff13re"), cond, n, 0, decode=False)
    check(a["forwards"] == b["forwards"] and torch.equal(a["R"][:, :3], b["R"][:, :3])
          and not torch.equal(a["R"][:, 3:], b["R"][:, 3:]),
          "_fn833: same forward counts, slice 0 unchanged, later slices differ")
    from dr import env as _env
    if _env.TAE_CKPT.exists():
        from dr.loaders import TAEDecoder
        tae = TAEDecoder(DEV)
        tae.model.float()
        rt = Runner(e13, e14, vae, tae=tae)
        vae.encoded.clear()
        res = rt.run(parse("d14_k2_r625_re_ff13re_tae"), cond, n, 0)
        tae_px = vae.encoded[0::2]  # 14B-side re-encodes come first in each slice, then the 1.3B side
        check(res["n_reencode"] == 2 * (n - 2) and res["video"].shape[0] == 9 + 12 * (n - 1)
              and all(abs(x - round(x * 10) / 10) > 1e-3 or x < -0.5 for x in tae_px),
              f"_tae: draft decoded by TAEW2.1 for the 14B re-encode, output still by the VAE {tae_px}")
        vae.encoded.clear()
    else:
        print(f"SKIP _tae check ({_env.TAE_CKPT} missing)")
    try:
        parse("dr_B_t625_skip")
        check(False, "skip without anchor/raw should be rejected")
    except ValueError:
        check(True, "skip with re-encoded first frame is rejected")
    print(f"all CPU checks passed in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
