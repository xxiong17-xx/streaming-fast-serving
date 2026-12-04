"""BIGSMALL reproduction: calibrate tau (skip threshold) and the late-exit threshold on held-out prompts.

tau (Sec. 4.3, "calibrated on heldout prompts for a target skip rate of 70%"):
  1. always-sketch rollouts on the held-out prompts give the change scores s_c (chunks >= 2);
     the first tau is their q-th percentile;
  2. --iters rounds of: run BIGSMALL with tau, measure the realised skip rate, bisect tau (geometric)
     -- the rollout and the run cap change which chunks can be skipped, so the percentile alone does
     not hit the target.  The tau whose skip rate is closest to the target is kept.
  NOT STATED: the skip rate's denominator.  We use the chunks whose budget the score decides
  (c >= 2): with chunk 1 forced and a run cap of 2, at most 4/6 = 67% of all non-plan chunks of an
  81-frame video can be skipped, so a 70% target only makes sense over c >= 2.
late exit ("a calibrated threshold"): theta = the --le_share quantile of the per-token change of the
  renderer's prediction between steps 2 and 3 on the same rollouts.  NOT STATED: the target share;
  --le_share 0.5 is our default.

  python scripts/bs_calibrate.py --prompts runs/bigsmall/heldout/prompts.json \\
      --embeds runs/bigsmall/heldout/embeds --out runs/bigsmall/calib.json --dev_s cuda:0 --dev_b cuda:0,cuda:1
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bigsmall.method import BigSmall, Config, Noise  # noqa: E402


def quantile(xs, q):
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--embeds", required=True)
    ap.add_argument("--out", default="runs/bigsmall/calib.json")
    ap.add_argument("--targets", type=int, nargs="+", default=[70, 50, 30])
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--le_share", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_chunks", type=int, default=7)
    ap.add_argument("--dev_s", default="cuda:0")
    ap.add_argument("--dev_b", default="cuda:1")
    ap.add_argument("--split", type=int, default=None)
    a = ap.parse_args()
    from bigsmall.load import load
    B, S, sched = load(a.dev_s, a.dev_b, a.split)
    gen = BigSmall(B, S, sched)
    prompts = json.load(open(a.prompts))["prompts"]
    conds = [torch.load(Path(a.embeds) / f"{p['id']:03d}.pt", map_location="cpu") for p in prompts]
    noises = [Noise(a.seed, p["prompt_en"], a.n_chunks) for p in prompts]

    def run(cfg, log_le=False):
        scores, modes = [], []
        gen.le_log = [] if log_le else None
        for c, nz in zip(conds, noises):
            _, st = gen.generate(cfg, c, nz, a.n_chunks)
            scores += [s["score"] for s in st if s["score"] is not None]
            modes += [s["mode"] for s in st if s["chunk"] >= 2]
        le = torch.cat(gen.le_log) if log_le else None
        gen.le_log = None
        return scores, sum(m == "skip" for m in modes) / max(len(modes), 1), le

    scores, _, le = run(Config(tau=None), log_le=True)
    theta = float(torch.quantile(le.float()[torch.randperm(le.numel())[:2_000_000]], a.le_share))
    print(f"[calib] {len(scores)} scores; late-exit theta at share {a.le_share}: {theta:.5f}")
    res = dict(prompts=a.prompts, n_prompts=len(prompts), le_share=a.le_share, le_theta=theta, tau={}, history={})
    for q in a.targets:
        target = q / 100
        hist, lo, hi = [], None, None
        tau = quantile(scores, target)
        for it in range(a.iters + 1):
            _, rate, _ = run(Config(tau=tau, le_theta=theta))
            hist.append(dict(tau=tau, skip_rate=rate))
            print(f"[calib] target {q}%: iter {it} tau={tau:.5f} -> skip {rate:.1%}", flush=True)
            if abs(rate - target) < 0.02 or it == a.iters:
                break
            if rate < target:      # skip iff s_c < tau: a larger tau skips more
                lo = (tau, rate)
            else:
                hi = (tau, rate)
            if lo and hi:          # interpolate the skip rate linearly inside the bracket
                w = (target - lo[1]) / max(hi[1] - lo[1], 1e-6)
                tau = lo[0] + min(max(w, 0.1), 0.9) * (hi[0] - lo[0])
            else:
                tau = tau * 2 if hi is None else tau / 2
        best = min(hist, key=lambda h: abs(h["skip_rate"] - target))
        res["tau"][str(q)] = best["tau"]
        res["history"][str(q)] = hist
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("le_theta", "tau")}, indent=1))


if __name__ == "__main__":
    main()
