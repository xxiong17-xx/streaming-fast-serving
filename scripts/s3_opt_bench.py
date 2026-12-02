"""Time-optimisation bench for d14_k2_r625_re_ff13re (doc section 10).

Measures, on the real split layout (1.3B + VAE on --dev0, 14B on --dev1):
  dec3 / dec1 / dec2   streaming VAE decode of 3 latents vs. 1 + 2 latents          (option A)
                       + check that 1+2 gives the same pixels as 3
  enc                  first-frame re-encode
  write3 / c_l         14B 3-frame cache write / one 14B denoise forward (3 cached frames)
  write1 / move2       14B 1-frame write + RoPE-shifted reuse of 2 frames' K/V        (option B)
  c_s / write13        1.3B refine forward / 1.3B cache write
  tae_dec1 / tae_dec3   TAEW2.1 streaming decode of 1 / 3 latents                       (option C)
  piped                (option F) a second copy of the 14B on --dev0 writes the cache layer by
                       layer and streams each layer's K/V to --dev1 over NVLink, while --dev1
                       already runs denoise step 1 one layer behind; checks the result equals
                       the serial write+denoise on --dev1
and prints the per-slice projection for each combination.

  python scripts/s3_opt_bench.py --dev0 cuda:0 --dev1 cuda:1 --out runs/step3/opt.json
  (add --no_pipe to skip loading the second 14B copy, e.g. if it does not fit)
"""
import argparse
import os
import statistics
import sys
import threading
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dr import env  # noqa: E402
from dr.engine import SliceEngine, FS  # noqa: E402
from dr.loaders import load_generator, make_scheduler  # noqa: E402
from dr.stack import build, mem_report  # noqa: E402
from dr.videoio import save_json  # noqa: E402

LAT = (16, 60, 104)


def rnd(dev, frames=3, seed=0):
    g = torch.Generator(device=dev)
    g.manual_seed(seed)
    return torch.randn((1, frames) + LAT, device=dev, dtype=torch.bfloat16, generator=g)


def ev_timer(fn, dev, iters, warmup):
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
    return statistics.median(ts)


def wall_timer(fn, devs, iters, warmup):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(iters):
        for d in devs:
            torch.cuda.synchronize(d)
        t0 = time.perf_counter()
        fn()
        for d in devs:
            torch.cuda.synchronize(d)
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def clone_cache(c):
    return [x.clone() if torch.is_tensor(x) else x for x in c]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev0", default="cuda:0")
    ap.add_argument("--dev1", default="cuda:1")
    ap.add_argument("--embeds", default="runs/embeds")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--no_pipe", action="store_true")
    ap.add_argument("--out", default="runs/step3/opt.json")
    a = ap.parse_args()
    load1 = os.getloadavg()[0]
    if load1 > 0.25 * (os.cpu_count() or 1):
        print(f"[opt] WARNING: load average {load1:.1f} -- timings will be inflated; run on an idle machine")
    env.setup()
    d0, d1 = torch.device(a.dev0), torch.device(a.dev1)
    e13, e14, vae = build(dev13=a.dev0, dev14=a.dev1, max13=12, max14=9, dev_vae=a.dev0)
    f = Path(a.embeds) / "000.pt"
    cond = torch.load(f) if f.exists() else torch.randn(1, 512, 4096, dtype=torch.bfloat16)
    e13.set_prompt(cond)
    e14.set_prompt(cond)
    T, chk = {}, {}
    it, wu = a.iters, a.warmup

    # ------------------------------------------------------------ VAE (option A)
    cache = vae.new_decode_cache()
    _, cache = vae.decode(rnd(d0, 3, 1), cache)  # slice 0 primes the causal cache
    _, cache = vae.decode(rnd(d0, 3, 2), cache)
    lat = rnd(d0, 3, 3)
    px3, _ = vae.decode(lat, clone_cache(cache))
    p1, c1 = vae.decode(lat[:, :1], clone_cache(cache))
    p2, _ = vae.decode(lat[:, 1:], c1)
    px12 = torch.cat([p1, p2], 1)
    chk["dec_1plus2_shape_ok"] = list(px12.shape) == list(px3.shape)
    chk["dec_1plus2_maxdiff"] = (px12.float() - px3.float()).abs().max().item() if chk["dec_1plus2_shape_ok"] else None
    chk["dec1_frames"] = p1.shape[1]
    T["dec3"] = ev_timer(lambda: vae.decode(lat, clone_cache(cache)), d0, it, wu)
    T["dec1"] = ev_timer(lambda: vae.decode(lat[:, :1], clone_cache(cache)), d0, it, wu)
    T["dec2"] = ev_timer(lambda: vae.decode(lat[:, 1:], clone_cache(c1)), d0, it, wu)
    T["clone_cache"] = ev_timer(lambda: clone_cache(cache), d0, it, wu)
    for k in ("dec3", "dec1", "dec2"):
        T[k] -= T["clone_cache"]
    px = torch.zeros(3, 480, 832, device=d0, dtype=torch.float16)
    T["enc"] = ev_timer(lambda: vae.encode_image(px), d0, it, wu)
    T["x"] = wall_timer(lambda: lat.to(d1), [d0, d1], it, wu)
    # option C: TAEW2.1 streaming decode of the draft stream (state keeps advancing; cost per call is steady)
    try:
        from dr.loaders import TAEDecoder
        tae = TAEDecoder(d0)
        st = {"c": tae.new_decode_cache()}
        _, st["c"] = tae.decode(rnd(d0, 3, 1), st["c"])

        def tdec(n):
            _, st["c"] = tae.decode(lat[:, :n], st["c"])
        T["tae_dec3"] = ev_timer(lambda: tdec(3), d0, it, wu)
        T["tae_dec1"] = ev_timer(lambda: tdec(1), d0, it, wu)
        T["tae_dec1_wall"] = wall_timer(lambda: tdec(1), [d0], it, wu)  # python-loop bound: check both
    except FileNotFoundError as e:
        print("[opt] skipping option C:", e)
    print("[opt] vae", {k: round(v, 3) for k, v in T.items()}, chk, flush=True)

    # ------------------------------------------------------------ 14B on dev1
    ctx, xn = rnd(d1, 3, 4), rnd(d1, 3, 5)
    e14.truncate(0)
    T["write3"] = ev_timer(lambda: e14.prefill(ctx, 0), d1, it, wu)
    e14.truncate(0)
    e14.prefill(ctx, 0)
    T["c_l"] = ev_timer(lambda: e14.forward(xn, 1000.0, 3), d1, it, wu)
    T["write1"] = ev_timer(lambda: e14.forward(ctx[:, :1], 0.0, 0, kind="prefill1"), d1, it, wu)

    def mv():
        e14.truncate(6)
        e14.move_block(4, 1, 2)
    T["move2"] = ev_timer(mv, d1, it, wu)
    # ------------------------------------------------------------ 1.3B on dev0
    x13 = rnd(d0, 3, 6)
    e13.truncate(0)
    T["write13"] = ev_timer(lambda: e13.prefill(x13, 0), d0, it, wu)
    T["c_s"] = ev_timer(lambda: e13.forward(x13, 625.0, 3), d0, it, wu)
    print("[opt] fwd", {k: round(v, 3) for k, v in T.items()}, flush=True)
    mem = dict(dev0=mem_report(d0), dev1=mem_report(d1))

    # ------------------------------------------------------------ option F
    if not a.no_pipe:
        torch.cuda.reset_peak_memory_stats(d0)
        mw = load_generator("krea14", d0)
        ew = SliceEngine(mw, make_scheduler(), 3, "krea14w", d0)
        # a layer's K/V is only needed inside that layer and is copied to dev1 right after it
        # (same stream -> the copy finishes before the next layer overwrites), so all 40 layers
        # share one 3-frame buffer: ~90 MB instead of 3.6 GB on dev0
        for c in ew.kv[1:]:
            c["k"], c["v"] = ew.kv[0]["k"], ew.kv[0]["v"]
        torch.cuda.empty_cache()
        ew.set_prompt(cond)
        mem["dev0_with_14B_copy"] = mem_report(d0)
        print("[opt] dev0 memory with 14B copy:", mem["dev0_with_14B_copy"], flush=True)
        L = ew.L
        ctx0 = ctx.to(d0)
        s1 = torch.cuda.Stream(d1)

        def serial():
            e14.truncate(0)
            e14.prefill(ctx, 0)
            return e14.forward(xn, 1000.0, 3)

        def piped():
            """GPU0 thread writes the cache layer by layer; GPU1 (side stream s1) waits per layer.
            Every cross-device copy_ also makes dev1's *current* stream wait for it, so s1 must be
            synchronised with dev1's default stream BEFORE any copy is issued -- otherwise s1 ends
            up waiting for all 40 copies and nothing overlaps (first version of this bench)."""
            evs = [torch.cuda.Event() for _ in range(L)]
            ready = [threading.Event() for _ in range(L)]  # CPU side: event l has been recorded
            s1.wait_stream(torch.cuda.current_stream(d1))
            err = []

            def post(l):
                def h(mod, inp, out):
                    for key in ("k", "v"):
                        e14.kv[l][key][:, :3 * FS].copy_(ew.kv[l][key][:, :3 * FS], non_blocking=True)
                    evs[l].record(torch.cuda.current_stream(d0))
                    ready[l].set()
                return h

            def pre(l):
                def h(mod, inp):
                    ready[l].wait()  # waiting on a not-yet-recorded CUDA event would be a no-op
                    torch.cuda.current_stream(d1).wait_event(evs[l])
                return h

            def gpu0():
                hs = [b.register_forward_hook(post(l)) for l, b in enumerate(ew.model.blocks)]
                try:
                    ew.truncate(0)
                    ew.prefill(ctx0, 0)
                except Exception as e:  # unblock GPU1 and re-raise in the main thread
                    err.append(e)
                    for r in ready:
                        r.set()
                finally:
                    for h in hs:
                        h.remove()
            th = threading.Thread(target=gpu0)
            th.start()
            e14.truncate(3)
            hs = [b.register_forward_pre_hook(pre(l)) for l, b in enumerate(e14.model.blocks)]
            try:
                with torch.cuda.stream(s1):
                    out = e14.forward(xn, 1000.0, 3)
            finally:
                for h in hs:
                    h.remove()
            th.join()
            if err:
                raise err[0]
            torch.cuda.current_stream(d1).wait_stream(s1)
            return out

        ref = serial()
        got = piped()
        torch.cuda.synchronize(d0)
        torch.cuda.synchronize(d1)
        chk["piped_maxdiff"] = (got.float() - ref.float()).abs().max().item()
        chk["piped_rel"] = ((got.float() - ref.float()).norm() / ref.float().norm()).item()
        T["serial_wall"] = wall_timer(serial, [d0, d1], it, wu)
        T["piped_wall"] = wall_timer(piped, [d0, d1], it, wu)
        T["write_wall_dev0"] = wall_timer(lambda: (ew.truncate(0), ew.prefill(ctx0, 0)), [d0], it, wu)
        print("[opt] piped", {k: round(T[k], 3) for k in ("serial_wall", "piped_wall")}, chk, flush=True)

    # ------------------------------------------------------------ projections (seconds per slice)
    g = T
    r13 = g["write13"] + g["c_s"] + g["dec3"] + g["enc"]           # 1.3B side incl. its re-encode + output decode
    P = {}
    P["now"] = dict(chain=g["dec3"] + g["enc"] + g["write3"] + 2 * g["c_l"], gpu0=r13)
    P["A"] = dict(chain=g["dec1"] + g["enc"] + g["write3"] + 2 * g["c_l"], gpu0=r13 + g["dec2"])
    P["A+B"] = dict(chain=g["dec1"] + g["enc"] + g["move2"] + g["write1"] + 2 * g["c_l"], gpu0=r13 + g["dec2"])
    if "piped_wall" in g:
        P["A+F"] = dict(chain=g["dec1"] + g["enc"] + g["x"] + g["piped_wall"] + g["c_l"],
                        gpu0=r13 + g["dec2"] + g["dec1"] + g["write3"])
    if "tae_dec3" in g:
        td1 = max(g["tae_dec1"], g["tae_dec1_wall"])
        td3 = max(g["tae_dec3"], g["tae_dec1_wall"] * 3)
        if "piped_wall" in g:
            P["A+C+F"] = dict(chain=td1 + g["enc"] + g["x"] + g["piped_wall"] + g["c_l"],
                              gpu0=r13 + td3 + g["write3"])
        P["C"] = dict(chain=td1 + g["enc"] + g["write3"] + 2 * g["c_l"], gpu0=r13 + td3)
    for v in P.values():
        v["per_slice"] = max(v["chain"], v["gpu0"])
    base = dict(krea_1gpu=g["write3"] + 5 * g["c_l"] + g["dec3"] + g["enc"],
                base14_1gpu=g["write3"] + 4 * g["c_l"] + g["dec3"] + g["enc"])
    base["base14_2gpu_ideal"] = base["base14_1gpu"] / 2
    print("\n| config | 14B chain (s) | GPU0 busy (s) | per slice (s) | vs Krea 1-GPU | vs 14B 2-GPU ideal |")
    print("|---|---|---|---|---|---|")
    for k, v in P.items():
        print(f"| {k} | {v['chain']:.2f} | {v['gpu0']:.2f} | {v['per_slice']:.2f} | "
              f"{base['krea_1gpu']/v['per_slice']:.2f}x | {base['base14_2gpu_ideal']/v['per_slice']:.2f}x |")
    print("baselines:", {k: round(v, 2) for k, v in base.items()})
    print("checks:", chk)
    out = dict(T=T, checks=chk, proj=P, base=base, mem=mem, loadavg=load1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    save_json(out, Path(a.out))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
