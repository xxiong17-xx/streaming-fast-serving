"""Step 3: per-op timing on the A6000s and the theoretical speedup.

Measured (CUDA events, warmup then median of --iters):
  c_s[k]   1.3B forward of one 3-frame slice with k cached frames
  c_l[k]   14B  forward of one 3-frame slice with k cached frames
  sync     1.3B context rebuild for each draft mode (A/C: 1 slice, B: 2 slices) +anchor
  write    14B cache-write forward of the newest refined slice (f=1)
  skip     14B in-place reuse of last-step K/V incl. RoPE shift (f=0) -- not free
  fuse     14B single forward over [context@t=0 + new@t*] (HiAR-style merge) vs write+c_l
  vae      streaming decode of one slice (3 latents -> 12 frames), fp16
  enc      single-frame encode (Krea first-frame re-encode)
  x        latent copy GPU0 -> GPU1 (0.6 MB)

Cost model (doc §2 step 3, extended with the measured extras):
  GPU0 = 4 c_s[ctx13] + sync + vae
  GPU1 = (m + polish) c_l[ctx14] + (f ? write : skip) + (14B first-frame re-encode ? vae + enc : 0)
  ours = max(GPU0, GPU1) + x            (mode A is serial: GPU0 + GPU1 + 2x)
  base = 1/2 * (write + (4 + polish) c_l[ctx14] + vae (+ enc))   ideal 2-GPU 14B pipeline
  speedup = base / ours ;  realtime ratio = per-slice time / 0.75 s

  python scripts/s3_timing.py --dev13 cuda:0 --dev14 cuda:1 [--variants dr_B_t625 ...]
"""
import argparse
import os
import json
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dr import env  # noqa: E402
from dr.stack import build, mem_report  # noqa: E402
from dr.variants import parse, main_set  # noqa: E402

# re-render the tables from an existing timing.json without touching the GPUs:
#   python scripts/s3_timing.py --from_json runs/step3/timing.json
from dr.videoio import save_json  # noqa: E402

LAT = (16, 60, 104)
SLICE_SEC = 0.75


def timer(fn, dev, iters, warmup):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(dev)
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(torch.cuda.current_stream(dev))
        fn()
        e.record(torch.cuda.current_stream(dev))
        torch.cuda.synchronize(dev)
        ts.append(s.elapsed_time(e) / 1000)
    ts.sort()
    return dict(med=statistics.median(ts), p90=ts[int(0.9 * (len(ts) - 1))], min=ts[0])


def rnd(dev, frames=3):
    return torch.randn((1, frames) + LAT, device=dev, dtype=torch.bfloat16)


D14_FIX = ["d14_k2_r625_re_ff13re", "d14_k2_r400_re_ff13re", "d14_k2_r250_re_ff13re",
           "d14_k2_r400_re_ff13re_sn"]

CTX_SLICES = {"A": 1, "C": 1, "B": 2, "A2": 2, "C2": 2}


def cost_model_rv(v, med):
    """Reverse split: GPU1 = 14B first k steps + its context prefill; GPU0 = 1.3B rest."""
    k = v.k14
    n14 = {"A": 1, "C": 1, "B": 2}[v.ctx]
    prefill = med["write[anc=0]"] + (med["write[anc=3]"] if n14 == 2 else 0.0)
    reenc = (med["vae"] + med["enc"]) if v.ctx in ("A", "B") else 0.0  # first ctx frame is a decoded R slice
    gpu1 = k * med[f"c_l[{3 * n14}]"] + prefill + reenc
    gpu0 = (4 - k) * med["c_s[3]"] + med["sync[1sl,anc=0]"] + med["vae"]
    serial = v.ctx == "A"
    ours = (gpu0 + gpu1 + 2 * med["x"]) if serial else max(gpu0, gpu1) + med["x"]
    base = (med["write[anc=0]"] + 4 * med["c_l[3]"] + med["vae"] + med["enc"]) / 2   # 14B no polish, 2 GPUs ideal
    krea = (med["write[anc=0]"] + 5 * med["c_l[3]"] + med["vae"] + med["enc"]) / 2
    first_ours = k * med["c_l[0]"] + 2 * med["x"] + (4 - k) * med["c_s[0]"] + med["vae"]
    first_base = 5 * med["c_l[0]"] + med["vae"]
    return dict(variant=v.name, serial=serial, gpu0=gpu0, gpu1=gpu1,
                bottleneck="GPU1" if gpu1 >= gpu0 else "GPU0", ours=ours, base=base, krea=krea,
                speedup=base / ours, speedup_vs_krea=krea / ours, rt_ratio=ours / SLICE_SEC,
                first_ours=first_ours, first_base=first_base)


def cost_model_d14(v, med):
    """14B drafts in k steps with its own 1-slice context; 1.3B refines (1-2 steps) with its own.
    Writing the context at a non-zero timestep costs the same forward as a clean write."""
    m13 = {0: 0, 625: 1, 833: 2, 937: 3}.get(v.t_star, 1)
    # Krea first-frame re-encode: ctx A uses the decoded R stream; ctx C needs the draft decoded (_re)
    reenc = (med["vae"] + med["enc"]) if (v.ctx == "A" or v.dec_draft) else 0.0
    gpu1 = v.k14 * med["c_l[3]"] + med["write[anc=0]"] + reenc
    gpu0 = (m13 * med["c_s[3]"] + med["sync[1sl,anc=0]"] if m13 else 0.0) + med["vae"] \
        + (med["enc"] if v.ff13 == "reencode" else 0.0)
    serial = v.ctx == "A"
    ours = (gpu0 + gpu1 + 2 * med["x"]) if serial else max(gpu0, gpu1) + med["x"]
    base = (med["write[anc=0]"] + 4 * med["c_l[3]"] + med["vae"] + med["enc"]) / 2
    krea = (med["write[anc=0]"] + 5 * med["c_l[3]"] + med["vae"] + med["enc"]) / 2
    first_ours = v.k14 * med["c_l[0]"] + med["x"] + (m13 * med["c_s[0]"] if m13 else 0.0) + med["vae"]
    first_base = 5 * med["c_l[0]"] + med["vae"]
    return dict(variant=v.name, serial=serial, gpu0=gpu0, gpu1=gpu1,
                bottleneck="GPU1" if gpu1 >= gpu0 else "GPU0", ours=ours, base=base, krea=krea,
                speedup=base / ours, speedup_vs_krea=krea / ours, rt_ratio=ours / SLICE_SEC,
                first_ours=first_ours, first_base=first_base)


def cost_model(v, med):
    """Per steady-state slice times (s) for variant v from measured medians."""
    if v.kind == "rv":
        return cost_model_rv(v, med)
    if v.kind == "d14":
        return cost_model_d14(v, med)
    anc = 3 if v.anchor else 0
    m = {625: 1, 833: 2, 937: 3}[v.t_star]
    pol = 1 if v.polish else 0
    n13 = CTX_SLICES[v.ctx]
    ctx13 = anc + 3 * n13
    ctx14 = anc + 3
    reenc14 = v.ff14 == "reencode" and not v.anchor
    gpu0 = 4 * med[f"c_s[{ctx13}]"] + med[f"sync[{n13}sl,anc={anc}]"] + med["vae"] \
        + (med["enc"] if v.ff13 == "reencode" and not v.anchor else 0)
    gpu1 = (m + pol) * med[f"c_l[{ctx14}]"] \
        + (med[f"write[anc={anc}]"] if v.cache == "keep" else med[f"skip[anc={anc}]"]) \
        + ((med["vae"] + med["enc"]) if reenc14 else 0)
    serial = v.ctx in ("A", "A2")
    ours = (gpu0 + gpu1 + 2 * med["x"]) if serial else max(gpu0, gpu1) + med["x"]
    # same-settings 14B baseline (same anchor / first-frame / polish choices), ideal 2-GPU pipeline
    base = (med[f"write[anc={anc}]"] + (4 + pol) * med[f"c_l[{ctx14}]"] + med["vae"] + (med["enc"] if reenc14 else 0)) / 2
    # Krea as released: no anchor, re-encode, t=0 polish
    krea = (med["write[anc=0]"] + 5 * med["c_l[3]"] + med["vae"] + med["enc"]) / 2
    first_ours = ((4 + pol) * med["c_l[0]"] + med["write[anc=0]"] + med["vae"]) if v.anchor else \
        (4 * med["c_s[0]"] + 2 * med["x"] + (m + pol) * med["c_l[0]"] + med["vae"])
    first_base = (4 + pol) * med["c_l[0]"] + med["vae"]
    return dict(variant=v.name, serial=serial, gpu0=gpu0, gpu1=gpu1,
                bottleneck="GPU1" if gpu1 >= gpu0 else "GPU0", ours=ours, base=base, krea=krea,
                speedup=base / ours, speedup_vs_krea=krea / ours, rt_ratio=ours / SLICE_SEC,
                first_ours=first_ours, first_base=first_base)


def measure(a):
    """Time every op on the GPUs.  1.3B forwards are CPU-launch-bound, so run this on an
    otherwise idle machine (no pip installs / other jobs), or c_s comes out inflated."""
    load1 = os.getloadavg()[0]
    if load1 > 0.25 * (os.cpu_count() or 1):
        print(f"[timing] WARNING: load average {load1:.1f} on {os.cpu_count()} CPUs -- 1.3B timings will be inflated")
    env.setup()
    d13, d14 = torch.device(a.dev13), torch.device(a.dev14)
    e13, e14, vae = build(dev13=a.dev13, dev14=a.dev14, max13=12, max14=9, dev_vae=a.dev13)
    f = Path(a.embeds) / "000.pt"
    cond = torch.load(f) if f.exists() else torch.randn(1, 512, 4096, dtype=torch.bfloat16)
    e13.set_prompt(cond)
    e14.set_prompt(cond)
    T = {}

    # fill caches with something
    def fill(eng, frames):
        eng.truncate(0)
        for p in range(0, frames, 3):
            eng.prefill(rnd(eng.device), p)

    x13, x14 = rnd(d13), rnd(d14)
    for k in (0, 3, 6, 9):
        fill(e13, k)
        T[f"c_s[{k}]"] = timer(lambda: e13.forward(x13, 625.0, k), d13, a.iters, a.warmup)
    for k in (0, 3, 6):
        fill(e14, k)
        T[f"c_l[{k}]"] = timer(lambda: e14.forward(x14, 625.0, k), d14, a.iters14, a.warmup)
        print({kk: round(v["med"], 3) for kk, v in T.items()}, flush=True)

    for anc in (0, 3):
        fill(e13, anc)
        for n in (1, 2):  # context slices rebuilt per draft (A/C: 1, B: 2)
            def sync(n=n, anc=anc):
                e13.truncate(anc)
                for j in range(n):
                    e13.prefill(x13, anc + 3 * j)
            T[f"sync[{n}sl,anc={anc}]"] = timer(sync, d13, a.iters, a.warmup)
        fill(e14, anc)
        T[f"write[anc={anc}]"] = timer(lambda anc=anc: e14.prefill(x14, anc), d14, a.iters14, a.warmup)
        fill(e14, anc + 6)
        src = anc + 3
        T[f"skip[anc={anc}]"] = timer(lambda src=src, anc=anc: (e14.truncate(src + 3), e14.move_block(src, anc, 3)),
                                      d14, a.iters14, a.warmup)
        fill(e14, anc)
        x6 = rnd(d14, 6)
        T[f"fuse[anc={anc}]"] = timer(lambda anc=anc: e14.forward(x6, [0.0] * 3 + [625.0] * 3, anc), d14,
                                      a.iters14, a.warmup)

    st = {"c": vae.new_decode_cache()}
    _, st["c"] = vae.decode(rnd(d13), st["c"])  # first slice primes the causal cache

    def dec():
        _, st["c"] = vae.decode(x13, st["c"])  # steady-state streaming decode: 3 latents -> 12 frames
    T["vae"] = timer(dec, d13, a.iters, a.warmup)
    px = torch.zeros(3, 480, 832, device=d13, dtype=torch.float16)
    T["enc"] = timer(lambda: vae.encode_image(px), d13, a.iters, a.warmup)
    if d13 != d14:
        import time as _t
        ts = []
        for i in range(a.iters + a.warmup):
            torch.cuda.synchronize(d13); torch.cuda.synchronize(d14)
            t0 = _t.perf_counter()
            y = x13.to(d14)
            torch.cuda.synchronize(d14)
            if i >= a.warmup:
                ts.append(_t.perf_counter() - t0)
        ts.sort()
        T["x"] = dict(med=statistics.median(ts), p90=ts[int(0.9 * (len(ts) - 1))], min=ts[0])
    else:
        T["x"] = dict(med=0.0, p90=0.0, min=0.0)
    return T, dict(mem13=mem_report(d13), mem14=mem_report(d14), loadavg=load1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev13", default="cuda:0")
    ap.add_argument("--dev14", default="cuda:1")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--iters14", type=int, default=20, help="14B forwards are ~1-2 s each on A6000")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--embeds", default="runs/embeds")
    ap.add_argument("--variants", nargs="*", default=None, help="rows to highlight (e.g. step-2 passing groups)")
    ap.add_argument("--out", default="runs/step3")
    ap.add_argument("--from_json", default=None, help="re-render tables from a saved timing.json (no GPU)")
    a = ap.parse_args()
    if a.from_json:
        T = json.load(open(a.from_json))["times"]
        mem = {}
    else:
        T, mem = measure(a)
    med = {k: v["med"] for k, v in T.items()}
    print(json.dumps({k: round(v, 4) for k, v in med.items()}, indent=1))

    # ---------------------------------------------------------- cost model
    model = lambda v: cost_model(v, med)  # noqa: E731

    names = []
    for n in main_set():
        if n.startswith("dr_"):
            names += [n, n + "_anc", n + "_anc_skip", n + "_raw", n + "_raw_skip", n + "_nopol", n + "_raw_skip_nopol"]
    names += [f"rv_{c}_k{k}" for c in ("A", "B", "C") for k in (1, 2)]
    from dr.variants import d14_set
    names += [n for n in d14_set() if n.startswith("d14_")] + ["d14_k2_re", "d14_k2_r625_re"] + D14_FIX
    rows = [model(parse(n)) for n in names]
    hl = set(a.variants or [])
    lines = ["# Step 3: measured per-op times (median, s)\n", "| op | median | p90 |", "|---|---|---|"]
    lines += [f"| {k} | {v['med']:.4f} | {v['p90']:.4f} |" for k, v in T.items()]
    lines += ["", f"c_s/c_l (no ctx) = {med['c_s[0]']/med['c_l[0]']:.3f};  fuse vs write+c_l (no anchor): "
              f"{med['fuse[anc=0]']:.3f} vs {med['write[anc=0]'] + med['c_l[3]']:.3f}", "",
              "# Cost model per steady-state slice (s)\n",
              "base = same-settings 14B on an ideal 2-GPU pipeline (½ of single-GPU time); "
              "vs Krea = against Krea as released (re-encode + t=0 step). Mode A is serial (reference only).\n",
              "| variant | GPU0 | GPU1 | bottleneck | ours | base | speedup | vs Krea | per-slice/0.75s | first slice ours / base |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["serial"], -r["speedup"])):
        star = " ⭐" if r["variant"] in hl else ""
        lines.append(f"| `{r['variant']}`{star} | {r['gpu0']:.2f} | {r['gpu1']:.2f} | {r['bottleneck']} | {r['ours']:.2f} | "
                     f"{r['base']:.2f} | **{r['speedup']:.2f}×** | {r['speedup_vs_krea']:.2f}× | {r['rt_ratio']:.1f} | "
                     f"{r['first_ours']:.1f} / {r['first_base']:.1f} |")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    save_json(dict(times=T, rows=rows, **mem), out / "timing.json")
    (out / "timing.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {out/'timing.md'}")


if __name__ == "__main__":
    main()
