"""BIGSMALL reproduction: generate videos for one or more methods, timing the DiT part.

Methods (paper rows):
  b14         Krea-Realtime-14B alone, 4 steps (reference)               Table 1
  s13         Self-Forcing-1.3B alone                                    Table 1
  bigsmall    plan + sketch/skip, approximate windowed lazy 14B cache, late exit      Table 1
  fast        BIGSMALL-Fast: plan chunk only                             Table 1
  srd1, srd2  SRDiffusion-style: 14B takes the first 1 / 2 steps of every chunk, exact dense cache   Table 1
  plan0, plan2           plan chunk none / 2 of 4 steps by the 14B       Table 4
  nocap                  no run cap                                      Table 4
  every_exact, every_win 14B step 1 on every chunk with an exact cache / windowed approximate cache
                         + late exit (our reading of Table 4's KV-cache rows)
  bigsmall_q50, bigsmall_q30   tau for 50% / 30% skip targets            Table 4
tau and the late-exit threshold come from scripts/bs_calibrate.py (runs/bigsmall/calib.json).

Videos: <out>/videos/<method>/<prompt_en>-<seed>.mp4 (VBench standard naming); per-video meta with
the DiT time T (s, excludes VAE decoding, as the paper), the VAE time and every chunk's decisions.

  python scripts/bs_generate.py --methods b14 s13 bigsmall fast --seeds 0 1 2 3 4 \\
      --prompts runs/bigsmall/vbench/prompts.json --embeds runs/bigsmall/vbench/embeds \\
      --out runs/bigsmall/vbench --calib runs/bigsmall/calib.json \\
      --dev_s cuda:0 --dev_b cuda:0,cuda:1 [--shard 0 --num_shards 1]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bigsmall.method import BigSmall, Config, Noise, timed  # noqa: E402

NEEDS = {"b14": "b", "s13": "s"}


def preset(name, calib):
    tau = lambda q: calib["tau"][str(q)] if calib else None  # noqa: E731
    le = calib.get("le_theta") if calib else None
    if name == "b14":
        return Config(method="b")
    if name == "s13":
        return Config(method="s")
    if name == "bigsmall":
        return Config(tau=tau(70), le_theta=le)
    if name.startswith("bigsmall_q"):
        return Config(tau=tau(int(name[len("bigsmall_q"):])), le_theta=le)
    if name == "fast":
        return Config(method="fast", le_theta=le)  # NOT STATED whether Fast keeps late exit
    if name in ("srd1", "srd2"):
        return Config(tau=None, sketch_steps=int(name[-1]), planner_cache="exact", planner_window=False)
    if name == "plan0":
        return Config(tau=tau(70), le_theta=le, plan_steps=0)
    if name == "plan2":
        return Config(tau=tau(70), le_theta=le, plan_steps=2)
    if name == "nocap":
        return Config(tau=tau(70), le_theta=le, run_cap=None)
    if name == "every_exact":
        return Config(tau=None, planner_cache="exact", planner_window=False)
    if name == "every_win":
        return Config(tau=None, le_theta=le)
    raise SystemExit(f"unknown method {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--embeds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--calib", default=None)
    ap.add_argument("--n_chunks", type=int, default=7, help="7 chunks = 81 frames")
    ap.add_argument("--first", type=int, default=None, help="only the first N prompts")
    ap.add_argument("--dev_s", default="cuda:0")
    ap.add_argument("--dev_b", default="cuda:1", help="one device, or two (comma) to split the 14B's blocks")
    ap.add_argument("--split", type=int, default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--save_latents", action="store_true")
    a = ap.parse_args()

    from bigsmall.load import load, load_vae
    from dr.sim import PixelStream
    from dr.videoio import save_mp4, save_json
    calib = json.load(open(a.calib)) if a.calib else None
    cfgs = {m: preset(m, calib) for m in a.methods}
    for m, c in cfgs.items():
        if c.method in ("bigsmall",) and c.tau is None and m not in ("srd1", "srd2", "every_exact", "every_win"):
            raise SystemExit(f"{m} needs --calib (tau)")
    need_b = any(c.method != "s" for c in cfgs.values())
    need_s = any(c.method != "b" for c in cfgs.values())
    B, S, sched = load(a.dev_s, a.dev_b, a.split, need_b, need_s)
    vae = load_vae(a.dev_s)
    gen = BigSmall(B, S, sched, dev_out=torch.device(a.dev_s))
    devs = sorted({torch.device(d) for d in [a.dev_s] + a.dev_b.split(",")}, key=str)

    prompts = json.load(open(a.prompts))["prompts"][:a.first]
    jobs = [(p, s, m) for p in prompts for s in a.seeds for m in a.methods][a.shard::a.num_shards]
    out = Path(a.out)
    todo = [j for j in jobs if not (out / "videos" / j[2] / f"{j[0]['prompt_en']}-{j[1]}.mp4").exists()]
    print(f"[gen] {len(jobs)} jobs in shard, {len(todo)} to run; configs:")
    for m, c in cfgs.items():
        print(f"  {m}: {c.to_json()}")
    warm = True
    t_all = time.time()
    for i, (p, seed, m) in enumerate(todo):
        cfg = cfgs[m]
        cond = torch.load(Path(a.embeds) / f"{p['id']:03d}.pt", map_location="cpu")
        noise = Noise(seed, p["prompt_en"], a.n_chunks)
        for d in devs:
            if d.type == "cuda":
                torch.cuda.reset_peak_memory_stats(d)
        if warm:  # one untimed warm-up generation per process (kernels, allocator)
            gen.generate(cfg, cond, noise, a.n_chunks)
            warm = False
        (lat, stats), t_dit = timed(lambda: gen.generate(cfg, cond, noise, a.n_chunks), devs)

        def decode():
            ps = PixelStream(vae)
            for c in range(a.n_chunks):
                ps.push(lat[:, 3 * c:3 * c + 3].to(vae.device))
            return ps.video()
        video, t_vae = timed(decode, devs)
        name = f"{p['prompt_en']}-{seed}"
        save_mp4(video, out / "videos" / m / f"{name}.mp4")
        if a.save_latents:
            (out / "latents" / m).mkdir(parents=True, exist_ok=True)
            torch.save(lat.cpu(), out / "latents" / m / f"{name}.pt")
        peak = {str(d): round(torch.cuda.max_memory_allocated(d) / 2**30, 2) for d in devs if d.type == "cuda"}
        save_json(dict(prompt=p, seed=seed, method=m, config=cfg.to_json(), dit_s=t_dit, vae_s=t_vae,
                       frames=1 + 4 * (3 * a.n_chunks - 1), peak_gib=peak, chunks=stats),
                  out / "meta" / m / f"{name}.json")
        modes = "".join({"plan": "P", "sketch": "S", "skip": ".", "b": "B", "s": "s"}.get(s["mode"], "?") for s in stats)
        eta = (time.time() - t_all) / (i + 1) * (len(todo) - i - 1)
        print(f"[gen] {i+1}/{len(todo)} {m:12s} p{p['id']:03d} s{seed}  DiT {t_dit:6.2f}s  VAE {t_vae:5.2f}s  "
              f"{modes}  ETA {eta/3600:.1f} h", flush=True)


if __name__ == "__main__":
    main()
