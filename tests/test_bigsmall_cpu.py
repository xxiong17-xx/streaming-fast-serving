"""CPU checks for bigsmall/ with two tiny random CausalWanModels (as tests/test_cpu_tiny.py).

  1. explicit forward == the model's own cached forward (dense; any token order)
  2. 14B-only / 1.3B-only == the native Self-Forcing/Krea loop (denoise, re-noise, t=0 context pass)
  3. always-sketch + exact dense planner cache == a hand-written SRDiffusion-style loop
  4. approximate cache with 100% moving tokens == exact windowed cache; with 25%: static tokens hold
     the previous frame's K re-rotated, V copied; slices before the first sparse encode unchanged
  5. decisions: tau = -inf / +inf, run cap, no cap, Fast, forced sketches after a prompt switch
  6. late exit: theta = 0 == off; theta > 0: exited tokens keep the step-3 prediction
  7. Eq. 3 change score: 0 for identical chunks and for a 1-token spatial shift
  8. rolling context: sink + 6 recent chunks, keys re-rotated (= RoPE applied at the new position)

  KREA_DIR=/path/to/krea_rt python tests/test_bigsmall_cpu.py
"""
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_cpu_tiny import tiny_model, check  # noqa: E402
from dr.engine import SliceEngine  # noqa: E402
from dr.loaders import make_scheduler  # noqa: E402
from bigsmall.fwd import Net, KVCache, FS  # noqa: E402
from bigsmall.method import BigSmall, Config, Noise, change_score, CH  # noqa: E402

DEV = torch.device("cpu")


def native(eng, noise, sched, n, first=None):
    """Self-Forcing / Krea causal_inference loop on the model's own forward (absolute positions)."""
    eng.truncate(0)
    out = []
    for c in range(n):
        x = noise.init[c]
        for k, t in enumerate(sched):
            x0 = eng.forward(x, t, CH * c)
            if k < len(sched) - 1:
                x = eng.add_noise(x0, noise.ren[c][k], sched[k + 1])
        eng.prefill(x0, CH * c)
        out.append(x0)
    return torch.cat(out, 1)


def main():
    t0 = time.time()
    mB, mS = tiny_model(2), tiny_model(1)
    cond = torch.randn(1, 512, 64)
    B, S = Net(mB, "B"), Net(mS, "S")
    eB = SliceEngine(mB, make_scheduler(), 21, "B", DEV)
    eS = SliceEngine(mS, make_scheduler(), 21, "S", DEV)
    eB.set_prompt(cond)
    eS.set_prompt(cond)
    bs = BigSmall(B, S, make_scheduler())
    n = 5
    noise = Noise(0, "p0", 12)

    # 1. forward parity
    B.set_prompt(cond)
    c = KVCache(B, 9)
    x0, x1 = noise.init[0], noise.init[1]
    eB.truncate(0)
    eB.prefill(x0, 0)
    ref = eB.forward(x1, 625.0, 3)
    B.forward(c, x0, 0.0, 0, head=False)
    c.commit(0, 3, 0)
    f = B.forward(c, x1, 625.0, 3)
    check(torch.equal(bs.x0_of(x1, f, 625.0), ref), "explicit forward == model forward (x0)")
    check(torch.equal(c.k[1][:, :6 * FS], eB.kv[1]["k"][:, :6 * FS]), "explicit forward == model forward (K cache)")
    c.n = 3
    f2 = B.forward(c, x1, 625.0, 3, idx=torch.randperm(3 * FS))
    check(torch.equal(f, f2), "sparse forward over all tokens (shuffled) == dense")

    # 2. single-model baselines == native loop
    lb, _ = bs.generate(Config(method="b"), cond, noise, n)
    check(torch.equal(lb, native(eB, noise, bs.full, n)), "14B-only == native causal loop")
    ls, _ = bs.generate(Config(method="s"), cond, noise, n)
    check(torch.equal(ls, native(eS, noise, bs.full, n)), "1.3B-only == native causal loop")
    check(torch.equal(lb[:, :3], bs.generate(Config(tau=None), cond, noise, 1)[0]), "plan chunk == 14B chunk 0")

    # 3. SRDiffusion-style (14B step 1 of every chunk, exact dense cache) == hand-written loop
    cfg = Config(tau=None, planner_cache="exact", planner_window=False)
    l3, st3 = bs.generate(cfg, cond, noise, n)
    eB.truncate(0)
    eS.truncate(0)
    out = []
    for ci in range(n):
        x = noise.init[ci]
        for k, t in enumerate(bs.full):
            e = eB if (ci == 0 or k == 0) else eS
            x0 = e.forward(x, t, CH * ci)
            if k < 3:
                x = e.add_noise(x0, noise.ren[ci][k], bs.full[k + 1])
        eB.prefill(x0, CH * ci)
        eS.prefill(x0, CH * ci)
        out.append(x0)
    check(torch.equal(l3, torch.cat(out, 1)), "always-sketch + exact dense planner cache == hand-written loop")

    # 4. approximate planner cache
    bs_full = BigSmall(B, S, make_scheduler())
    cfg_ex = Config(tau=None, planner_cache="exact", planner_window=True)
    lex, _ = bs_full.generate(cfg_ex, cond, noise, n)
    la1, sa1 = bs.generate(Config(tau=None, top=1.0), cond, noise, n)
    check(torch.equal(la1, lex), "approx cache with every token moving == exact windowed cache")
    la, sa = bs.generate(Config(tau=None), cond, noise, n)
    check(torch.equal(la[:, :6], lex[:, :6]) and not torch.equal(la, lex),
          "approx 25%: chunks 0-1 unchanged (first sparse encode, of chunk 1, feeds chunk 2), later differ")
    fr = [s["b_tokens"] for s in sa if s["b_tokens"] is not None]
    check(len(fr) == n - 2 and all(0.25 <= x <= 1 for x in fr), f"sparse encodes from chunk 2 on, token share {fr}")
    check([s["b_dense"] for s in sa] == [0, 1, 0, 0, 0], f"only chunk 0 encoded densely {[s['b_dense'] for s in sa]}")
    # K/V content: replay the lazy encodes of chunks 0, 1, 2 into a fresh cache
    bs2 = BigSmall(B, S, make_scheduler())
    bs2.generate(Config(tau=None), cond, noise, 4)          # chunk 2 is encoded when chunk 3 runs
    C2 = bs2.CB
    check(C2.slot_of(1, 2) is None and C2.slot_of(2, 0) is not None, "window at chunk 3 = sink + chunk 2")
    bs3 = BigSmall(B, S, make_scheduler())
    bs3.CB, bs3.out = KVCache(B, 9), bs2.out
    st = dict(b_dense=0, b_sparse=0, b_tokens=[])
    for j in range(3):
        bs3._encode_b(j, Config(tau=None), st)
    C3 = bs3.CB
    from bigsmall.method import token_change
    import torch.nn.functional as Fn
    d = token_change(bs2.out[2][:, 0:1], bs2.out[1][:, 2:3])
    top = torch.zeros(FS)
    top[d.topk(390).indices] = 1
    static = torch.nonzero(Fn.max_pool2d(top.view(1, 1, 30, 52), 3, 1, 1).flatten() == 0).flatten()
    a, b = C3.slot_of(1, 2), C3.slot_of(2, 0)
    ok = st["b_dense"] == 1 and st["b_sparse"] == 2 and len(static) > 0
    for li in range(len(C3.k)):
        want = B.rerotate(C3.k[li][:, a * FS:(a + 1) * FS], 6 - 5)
        got = C3.k[li][:, b * FS:(b + 1) * FS]
        ok &= torch.allclose(got[:, static].float(), want[:, static].float(), atol=1e-2)
        ok &= torch.equal(C3.v[li][:, b * FS + static], C3.v[li][:, a * FS + static])
    check(ok, f"static tokens ({len(static)}/{FS}) of chunk 2 frame 0 = chunk 1 frame 2's K re-rotated +1, V copied")
    sb = C2.slot_of(2, 0)
    check(torch.equal(C2.k[1][:, sb * FS:(sb + 3) * FS], C3.k[1][:, b * FS:(b + 3) * FS]),
          "the same sparse encode happens inside generate()")

    # 5. decisions
    _, st = bs.generate(Config(tau=-1e9), cond, noise, 8)
    check([s["mode"] for s in st] == ["plan"] + ["sketch"] * 7, "tau=-inf: every chunk sketched")
    _, st = bs.generate(Config(tau=1e9), cond, noise, 8)
    m = [s["mode"] for s in st]
    check(m == ["plan", "sketch", "skip", "skip", "sketch", "skip", "skip", "sketch"], f"tau=+inf, run cap 2: {m}")
    _, st = bs.generate(Config(tau=1e9, run_cap=None), cond, noise, 6)
    check([s["mode"] for s in st] == ["plan", "sketch"] + ["skip"] * 4, "no run cap: chunk 1 forced, rest skipped")
    _, st = bs.generate(Config(method="fast"), cond, noise, 5)
    check([s["mode"] for s in st] == ["plan"] + ["skip"] * 4 and sum(s["b_dense"] + s["b_sparse"] for s in st) == 0,
          "Fast: plan chunk only, the 14B cache is never written")
    _, st = bs.generate(Config(tau=1e9, run_cap=None, switch_every=4), [cond, torch.randn(1, 512, 64)], noise, 10)
    m = [s["mode"] for s in st]
    check(m == ["plan", "sketch", "skip", "skip", "sketch", "sketch", "skip", "skip", "sketch", "sketch"],
          f"prompt switch every 4: first two chunks after a switch sketched {m}")
    _, st = bs.generate(Config(tau=None, plan_steps=0), cond, noise, 3)
    check([s["F"] for s in st] == [0, 1, 1], "plan chunk none (ablation): F = 0, 1, 1")

    # 6. late exit
    l0, _ = bs.generate(Config(tau=None, le_theta=0.0), cond, noise, n)
    check(torch.equal(l0, la), "late exit theta = 0 == off")
    # theta between the smallest and largest per-token change of chunk 1 -> some tokens exit
    import bigsmall.method as BM
    seen = []
    orig = BM.token_change
    BM.token_change = lambda a_, b_: (seen.append(orig(a_, b_)) or seen[-1])
    bs.generate(Config(tau=None, le_theta=0.0), cond, noise, 2)
    BM.token_change = orig
    theta = float(seen[-1].median())
    lle, sle = bs.generate(Config(tau=None, le_theta=theta), cond, noise, n)
    fr = [s["le_frac"] for s in sle[1:]]
    check(not torch.equal(lle, la) and torch.equal(lle[:, :3], la[:, :3]) and abs(fr[0] - 0.5) < 0.01
          and all(0 < x < 1 for x in fr), f"late exit theta = median change: ~half the tokens exit {[round(x, 2) for x in fr]}")
    lall, sall = bs.generate(Config(tau=None, le_theta=1e9), cond, noise, 2)
    check(sall[1]["le_frac"] == 1.0 and not torch.equal(lall[:, 3:], la[:, 3:6]), "theta = inf: every token exits")

    # 7. Eq. 3
    a = torch.randn(1, 3, 16, 60, 104)
    check(change_score(a, a) == 0.0, "change score 0 for identical chunks")
    sh = torch.roll(a, shifts=(2, 2), dims=(3, 4))          # one token = 2 latent pixels
    s_sh, s_rand = change_score(sh, a), change_score(torch.randn_like(a), a)
    check(s_sh < 0.2 * s_rand, f"1-token shift is matched within +-2 ({s_sh:.3f} vs random {s_rand:.3f})")

    # 8. rolling context + re-rotation
    k = torch.randn(1, 3 * FS, 2, 128)
    from wan.modules.causal_model import causal_rope_apply
    grid = torch.tensor([[3, 30, 52]])
    r6 = causal_rope_apply(k, grid, mS.freqs, start_frame=6)
    r3 = causal_rope_apply(k, grid, mS.freqs, start_frame=3)
    check((S.rerotate(r6, -3).float() - r3.float()).abs().max() < 1e-4, "re-rotation 6 -> 3 == RoPE at 3")
    _, st = bs.generate(Config(method="s"), cond, noise, 10)
    fr = bs.CS.frames
    check([c for c, _, _ in fr][::3] == [0, 3, 4, 5, 6, 7, 8, 9] and [p for _, _, p in fr] == list(range(24)),
          f"rolling: sink + 6 recent chunks + the last one, positions contiguous ({len(fr)} frames)")
    print(f"all bigsmall CPU checks passed in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
