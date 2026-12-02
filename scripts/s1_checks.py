"""Step 1: environment + baselines + single-slice refine sanity.  No pipeline yet.

Sub-checks (run in this order; each writes runs/step1/<check>/...):

  exact     1.3B drafts, the same 1.3B "refines" at t*=1000 reusing the init and
            step noise.  noise(D,1000) is pure noise, so this must reproduce the
            1.3B baseline exactly -> proves the add-noise / schedule / KV plumbing.
  refine13  1.3B as both draft and refiner at t* = 625/833/937.  Look for
            artifacts; R-vs-D change should grow with t*.
  mem       14B alone on one GPU (with and without anchor), then 1.3B+14B+VAE on
            one GPU (the step-2 layout, worst case: anchor + context B).
            Reports peak memory.
  base      Baselines on a few prompts: 1.3B (sliding window), 1.3B Self-Forcing
            native (full cache, <=7 slices), 14B Krea native (reencode + t=0 polish),
            and the 14B ablations raw-first-frame / no-polish / anchor.
  dr        One draft/refine smoke run (B, t*=625) with the 14B, for eyeballing.

  python scripts/s1_checks.py                 # all checks, 1 prompt (sanity only, ~20-25 min)
  python scripts/s1_checks.py --n_prompts 3   # same on all 3 pilot prompts
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dr import env  # noqa: E402
from dr.sim import Runner, Variant  # noqa: E402
from dr.stack import build, load_embeds, load_prompts, mem_report  # noqa: E402
from dr.videoio import save_mp4, save_json  # noqa: E402


def free():
    """call after `del`-ing the caller's references (a helper can't drop them)"""
    gc.collect()
    torch.cuda.empty_cache()


def one_gpu_test(gpu, cond, pid, n_slices):
    """1.3B + 14B + VAE on one GPU, worst case (anchor + context B).  Runs in its own
    frame so every reference is gone when it returns, even after an OOM."""
    dev = torch.device(gpu)
    out = {}
    try:
        torch.cuda.reset_peak_memory_stats(dev)
        e13, e14, vae = build(dev13=gpu, dev14=gpu, max13=12, max14=9)
        r = Runner(e13, e14, vae)
        out["one_gpu_after_load"] = mem_report(dev)
        r.run(Variant("dr_B_t625_anchor", "dr", ctx="B", t_star=625, anchor=True), cond, n_slices, pid)
        torch.cuda.synchronize()
        out["one_gpu_dr_anchor"] = mem_report(dev)
        out["one_gpu_layout_ok"] = True
    except torch.cuda.OutOfMemoryError as ex:
        out["one_gpu_layout_ok"] = False
        out["one_gpu_error"] = str(ex)[:300]
        print("[mem] 1.3B+14B on one GPU: OOM -> use --layout split in step 2")
    return out


def run_and_save(runner, v, cond, n, pid, out_dir):
    t0 = time.time()
    res = runner.run(v, cond, n, prompt_id=pid)
    torch.cuda.synchronize()
    dt = time.time() - t0
    save_mp4(res["video"], out_dir / v.name / f"{pid:03d}.mp4")
    torch.save({"R": res["R"], "D": res["D"]}, out_dir / v.name / f"{pid:03d}.pt")
    meta = {k: res[k] for k in ("variant", "slice_stats", "forwards", "n_reencode")}
    meta["sec"] = round(dt, 1)
    save_json(meta, out_dir / v.name / f"{pid:03d}.json")
    print(f"  {v.name:28s} prompt {pid:03d}: {dt:6.1f}s  forwards={res['forwards']}")
    return res, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", nargs="+", default=["exact", "refine13", "mem", "base", "dr"])
    ap.add_argument("--prompts", default="runs/prompts.json")
    ap.add_argument("--embeds", default="runs/embeds")
    ap.add_argument("--out", default="runs/step1")
    ap.add_argument("--n_prompts", type=int, default=1)
    ap.add_argument("--n_slices", type=int, default=7)
    ap.add_argument("--gpu", default="cuda:0")
    ap.add_argument("--dev13", default=None, help="base/dr checks: GPU for 1.3B+VAE (default --gpu)")
    ap.add_argument("--dev14", default=None, help="base/dr checks: GPU for 14B (default --gpu)")
    a = ap.parse_args()
    env.setup()
    out = Path(a.out)
    P = load_prompts(a.prompts)["prompts"][: a.n_prompts]
    summary = {}

    # ------------------------------------------------------------- 1.3B only
    if {"exact", "refine13"} & set(a.check):
        e13, _, vae = build(dev13=a.gpu, max13=21)
        r = Runner(e13, None, vae)
        if "exact" in a.check:
            res = []
            for p in P[:2]:
                cond = load_embeds(a.embeds, p["id"])
                b = r.run(Variant("base13", "base13"), cond, a.n_slices, p["id"], decode=False)["R"]
                x = r.run(Variant("exact1000", "refine13", t_star=1000, exact_test=True), cond, a.n_slices,
                          p["id"], decode=False)["R"]
                d = (b.float() - x.float()).abs().max().item()
                rel = ((b.float() - x.float()).norm() / b.float().norm()).item()
                res.append(dict(prompt=p["id"], max_abs=d, rel_l2=rel))
                print(f"[exact] prompt {p['id']}: max|diff|={d:.3e} rel={rel:.3e}  ({'PASS' if rel < 1e-3 else 'FAIL'})")
            summary["exact"] = res
        if "refine13" in a.check:
            rows = []
            for p in P:
                cond = load_embeds(a.embeds, p["id"])
                run_and_save(r, Variant("base13", "base13"), cond, a.n_slices, p["id"], out / "refine13")
                run_and_save(r, Variant("base13_native", "base13_native"), cond, min(a.n_slices, 7), p["id"],
                             out / "refine13")
                for ts in (625, 833, 937):
                    _, m = run_and_save(r, Variant(f"refine13_t{ts}", "refine13", t_star=ts), cond, a.n_slices,
                                        p["id"], out / "refine13")
                    rl = [s["rel_l2"] for s in m["slice_stats"]]
                    rows.append(dict(prompt=p["id"], t_star=ts, rel_l2_mean=sum(rl) / len(rl)))
                    print(f"[refine13] prompt {p['id']} t*={ts}: mean ||R-D||/||D|| = {rows[-1]['rel_l2_mean']:.3f}")
            summary["refine13"] = rows
        del e13, vae, r
        free()

    # ------------------------------------------------------------ memory
    if "mem" in a.check:
        dev = torch.device(a.gpu)
        cond = load_embeds(a.embeds, P[0]["id"])
        torch.cuda.reset_peak_memory_stats(dev)
        _, e14, vae = build(dev14=a.gpu, max14=9)
        r = Runner(None, e14, vae)
        mem = {"after_load_14b": mem_report(dev)}
        for v in (Variant("base14", "base14"), Variant("base14_anchor", "base14", anchor=True)):
            torch.cuda.reset_peak_memory_stats(dev)
            t0 = time.time()
            r.run(v, cond, a.n_slices, P[0]["id"])
            torch.cuda.synchronize()
            mem[v.name] = dict(**mem_report(dev), sec_per_slice=round((time.time() - t0) / a.n_slices, 2))
            print(f"[mem] {v.name}: {mem[v.name]}")
        del e14, vae, r
        free()
        # step-2 layout: everything on one GPU, worst case
        mem.update(one_gpu_test(a.gpu, cond, P[0]["id"], a.n_slices))
        free()
        print("[mem]", json.dumps(mem, indent=1))
        summary["mem"] = mem

    # --------------------------------------------------------- baselines / dr
    if {"base", "dr"} & set(a.check):
        e13, e14, vae = build(dev13=a.dev13 or a.gpu, dev14=a.dev14 or a.gpu, max13=12, max14=9)
        r = Runner(e13, e14, vae)
        variants = []
        if "base" in a.check:
            variants += [Variant("base14", "base14"),
                         Variant("base14_raw", "base14", ff14="raw"),
                         Variant("base14_nopolish", "base14", polish=False),
                         Variant("base14_anchor", "base14", anchor=True)]
        if "dr" in a.check:
            variants += [Variant("dr_B_t625", "dr", ctx="B", t_star=625)]
        for p in P:
            cond = load_embeds(a.embeds, p["id"])
            for v in variants:
                run_and_save(r, v, cond, a.n_slices, p["id"], out / "base")
        del e13, e14, vae, r
        free()

    save_json(summary, out / "summary.json")
    print(f"\nwrote {out/'summary.json'}; videos under {out}/*/<variant>/")


if __name__ == "__main__":
    main()
