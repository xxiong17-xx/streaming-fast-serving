"""Step 2: offline quality grid.  Sequential execution, identical output to the
real pipeline.  Resumable: finished (variant, prompt) pairs are skipped.

Main grid (A/B/C x t* + 2 baselines) on all prompts, both GPUs each holding 1.3B+14B:
  CUDA_VISIBLE_DEVICES=0 python scripts/s2_grid.py --set main --shard 0 --num_shards 2 &
  CUDA_VISIBLE_DEVICES=1 python scripts/s2_grid.py --set main --shard 1 --num_shards 2 &

If step 1 said the one-GPU layout OOMs:  --layout split  (1.3B+VAE on cuda:0, 14B on cuda:1, one process).

Ablations on the 2-3 best main-grid groups (anchor / cache write / first frame):
  ... --set ablate --best dr_B_t625 dr_C_t833
Long-stream drift (30 s = 40 slices) on the long prompts:
  ... --set long --best dr_B_t625 --n_slices 40 --out runs/step2_long
Any explicit list:
  ... --variants dr_A2_t625 dr_C2_t625
"""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dr import env  # noqa: E402
from dr.sim import Runner  # noqa: E402
from dr.stack import build, load_embeds, load_prompts, mem_report  # noqa: E402
from dr.variants import parse, main_set, ablation_set, long_set, rv_set, d14_set, opt_set, s13_set, bench_set, split_set, fn_set  # noqa: E402
from dr.videoio import save_mp4, save_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["main", "ablate", "long", "rv", "d14", "opt", "s13", "bench", "split", "fn", "none"], default="main")
    ap.add_argument("--best", nargs="*", default=[])
    ap.add_argument("--variants", nargs="*", default=[])
    ap.add_argument("--prompts", default="runs/prompts.json")
    ap.add_argument("--embeds", default="runs/embeds")
    ap.add_argument("--out", default="runs/step2")
    ap.add_argument("--n_slices", type=int, default=7)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--layout", choices=["one", "split"], default="one")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save_drafts", action="store_true", help="also decode+save the draft stream videos")
    ap.add_argument("--no_latents", action="store_true", help="do not save R/D latents (~8 MB per video)")
    a = ap.parse_args()
    env.setup()

    names = list(a.variants)
    if a.set == "main":
        names = main_set() + names
    elif a.set == "ablate":
        assert a.best, "--set ablate needs --best"
        names = ablation_set(a.best) + names
    elif a.set == "rv":
        names = rv_set() + names
    elif a.set == "d14":
        names = d14_set() + names
    elif a.set == "opt":
        names = opt_set() + names
    elif a.set == "s13":
        names = s13_set() + names
    elif a.set == "bench":
        names = bench_set() + names
    elif a.set == "split":
        names = split_set() + names
    elif a.set == "fn":
        names = fn_set() + names
    elif a.set == "long":
        assert a.best, "--set long needs --best"
        names = long_set(a.best) + names
    names = list(dict.fromkeys(names))
    variants = [parse(n) for n in names]

    pj = load_prompts(a.prompts)
    prompts = pj["prompts"]
    if a.set == "long":
        ids = set(pj["long_ids"])
        prompts = [p for p in prompts if p["id"] in ids]
    out = Path(a.out)
    # shard over (prompt, variant) pairs, not prompts, so 2 GPUs stay balanced with only 3 prompts;
    # the split is fixed before skipping finished pairs, so restarts never duplicate work
    pairs = [(p, v) for p in prompts for v in variants][a.shard::a.num_shards]
    todo = [(p, v) for p, v in pairs if not (out / "videos" / v.name / f"{p['id']:03d}.mp4").exists()]
    print(f"[grid] {len(variants)} variants x {len(prompts)} prompts, shard {a.shard}/{a.num_shards}: "
          f"{len(pairs)} pairs, {len(todo)} to run: {names}")
    if not todo:
        return

    need13 = any(v.kind != "base14" for v in variants)
    need14 = any(v.kind not in ("base13", "base13_native") for v in variants)
    max13 = 21 if any(v.kind == "base13_native" for v in variants) else 12
    if a.layout == "one":
        e13, e14, vae = build(dev13="cuda:0" if need13 else None, dev14="cuda:0" if need14 else None,
                              max13=max13, max14=9)
    else:
        e13, e14, vae = build(dev13="cuda:0" if need13 else None, dev14="cuda:1" if need14 else None,
                              max13=max13, max14=9, dev_vae="cuda:0")
    tae = None
    if any(getattr(v, "tae", False) for v in variants):
        from dr.loaders import TAEDecoder
        tae = TAEDecoder(vae.device)
    runner = Runner(e13, e14, vae, seed=a.seed, tae=tae)
    print("[grid] memory after load:", mem_report("cuda:0"))

    t_all = time.time()
    for k, (p, v) in enumerate(todo):
        pid = p["id"]
        cond = load_embeds(a.embeds, pid)
        t0 = time.time()
        res = runner.run(v, cond, a.n_slices, prompt_id=pid)
        torch.cuda.synchronize()
        dt = time.time() - t0
        save_mp4(res["video"], out / "videos" / v.name / f"{pid:03d}.mp4")
        if not a.no_latents:
            (out / "latents" / v.name).mkdir(parents=True, exist_ok=True)
            torch.save({"R": res["R"], "D": res["D"]}, out / "latents" / v.name / f"{pid:03d}.pt")
        if a.save_drafts and res["D"] is not None and v.kind in ("dr", "rv", "d14"):
            from dr.sim import PixelStream
            ps = PixelStream(vae)
            for i in range(a.n_slices):
                ps.push(res["D"][:, 3 * i:3 * i + 3].to(vae.device))
            save_mp4(ps.video(), out / "videos_draft" / v.name / f"{pid:03d}.mp4")
        meta = dict(prompt=p, variant=res["variant"], slice_stats=res["slice_stats"], forwards=res["forwards"],
                    n_reencode=res["n_reencode"], sec=round(dt, 1), n_slices=a.n_slices, seed=a.seed)
        save_json(meta, out / "meta" / v.name / f"{pid:03d}.json")
        eta = (time.time() - t_all) / (k + 1) * (len(todo) - k - 1)
        print(f"[grid] {k+1}/{len(todo)} {v.name:24s} p{pid:03d} {dt:6.1f}s  fwd={res['forwards']}  "
              f"ETA {eta/60:.0f} min", flush=True)
    print("[grid] done; peak memory:", mem_report("cuda:0"))


if __name__ == "__main__":
    main()
