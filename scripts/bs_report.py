"""BIGSMALL reproduction: VBench (standard mode, official normalisation, Total = (4 Q + S) / 5) with
paired bootstrap 95% CIs against the 14B model, plus the speed columns of Table 1 (DiT time T per
video without VAE decoding, FPS = frames / T, speed-up vs b14; end-to-end speed-up with VAE).

  # eval env (VBench installed; detectron2 for the GRiT dimensions)
  python scripts/bs_report.py --root runs/bigsmall/vbench --full_info VBench_full_info.json --eval
  # table only (any env)
  python scripts/bs_report.py --root runs/bigsmall/vbench
"""
import argparse
import json
import random
import sys
import traceback
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s4_vbench_std import NORMALIZE, WEIGHT, QUALITY, SEMANTIC  # noqa: E402


def run_vbench(root, full_info, methods, dims, device):
    import torch
    from vbench import VBench
    out = root / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    bench = None
    for m in methods:
        for dim in dims:
            res = out / f"{m}__{dim}_eval_results.json"
            if res.exists():
                continue
            print(f"[vbench] {m} / {dim}", flush=True)
            bench = bench or VBench(torch.device(device), str(full_info), str(out))
            try:
                bench.evaluate(videos_path=str(root / "videos" / m), name=f"{m}__{dim}", dimension_list=[dim],
                               local=False, read_frame=False, mode="vbench_standard")
            except Exception:
                traceback.print_exc()


def per_video(root, m):
    """dim -> (official mean, {prompt key: [per-video scores]}) from VBench's eval_results files.
    Per-video values are rescaled to the official mean (some dimensions, e.g. imaging_quality, list
    per-video scores on a 0-100 scale but report the mean on 0-1).  Dimensions with no video in the
    prompt set (official mean NaN) are left out."""
    out = {}
    for f in (root / "metrics").glob(f"{m}__*_eval_results.json"):
        dim = f.name[len(m) + 2: -len("_eval_results.json")]
        r = json.load(open(f)).get(dim)
        if not r or r[0] is None or r[0] != r[0]:
            continue
        d = defaultdict(list)
        for e in (r[1] if len(r) > 1 and isinstance(r[1], list) else []):
            if isinstance(e, dict) and "video_path" in e and isinstance(e.get("video_results"), (int, float, bool)):
                key = Path(e["video_path"]).stem.rsplit("-", 1)[0]
                d[key].append(float(e["video_results"]))
        vals = [x for v in d.values() for x in v]
        mu = sum(vals) / len(vals) if vals else 0.0
        if vals and mu:
            k = float(r[0]) / mu
            d = {key: [x * k for x in v] for key, v in d.items()}
        out[dim] = (float(r[0]), dict(d))
    return out


def partial(raw):
    """Quality / Semantic / Total over the dimensions present (official weights and normalisation);
    equals the official score when all 16 are present."""
    norm = {d: (raw[d] - lo) / (hi - lo) * WEIGHT[d] for d, (lo, hi) in NORMALIZE.items() if raw.get(d) is not None}

    def group(ds):
        ds = [d for d in ds if d in norm]
        return sum(norm[d] for d in ds) / sum(WEIGHT[d] for d in ds) if ds else None
    q, s = group(QUALITY), group(SEMANTIC)
    return dict(quality=q, semantic=s, total=(4 * q + s) / 5 if None not in (q, s) else None)


def scores_on(pv, keys):
    raw = {}
    for dim, (mean, d) in pv.items():
        vals = [x for k in keys for x in d.get(k, [])]
        raw[dim] = sum(vals) / len(vals) if vals else mean
    return partial(raw), raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/bigsmall/vbench")
    ap.add_argument("--full_info", default=None)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--ref", default="b14")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    root = Path(a.root)
    methods = a.methods or sorted(p.name for p in (root / "videos").iterdir() if p.is_dir())
    if a.eval:
        assert a.full_info, "--full_info VBench_full_info.json"
        run_vbench(root, a.full_info, methods, QUALITY + SEMANTIC, a.device)

    # ---- speed
    speed = {}
    for m in methods:
        metas = [json.load(open(f)) for f in (root / "meta" / m).glob("*.json")]
        if metas:
            T = sum(x["dit_s"] for x in metas) / len(metas)
            V = sum(x["vae_s"] for x in metas) / len(metas)
            fr = metas[0]["frames"]
            ch = [c for x in metas for c in x["chunks"] if c["chunk"] >= 1]
            speed[m] = dict(n=len(metas), T=T, vae=V, fps=fr / T, skip=sum(c["mode"] == "skip" for c in ch) / max(len(ch), 1),
                            le=sum(c["le_frac"] for c in ch) / max(len(ch), 1),
                            peak=max((max(x["peak_gib"].values()) for x in metas if x["peak_gib"]), default=None))
    # ---- quality + paired bootstrap
    pv = {m: per_video(root, m) for m in methods}
    ref = pv.get(a.ref)
    keys = sorted(set.intersection(*[set(k for _, d in p.values() for k in d) for p in pv.values() if p])) if any(pv.values()) else []
    rng = random.Random(0)
    lines = ["| method | videos | DiT s | FPS | speed-up | e2e speed-up | skip | late exit | Total | Quality | Semantic "
             "| ΔSem [95% CI] | ΔTotal [95% CI] | Dynamic | Multi-obj | peak GiB |",
             "|" + "---|" * 16]
    pct = lambda x: "—" if x is None else f"{100 * x:.2f}"  # noqa: E731
    for m in methods:
        sp = speed.get(m, {})
        agg, raw = scores_on(pv[m], keys) if pv[m] else (dict(total=None, quality=None, semantic=None), {})
        dsem = dtot = "—"
        if ref and pv[m] and m != a.ref and keys:
            ds, dt = [], []
            for _ in range(a.boot):
                ks = [rng.choice(keys) for _ in keys]
                g1, _ = scores_on(pv[m], ks)
                g0, _ = scores_on(ref, ks)
                if None not in (g1["semantic"], g0["semantic"]):
                    ds.append(100 * (g1["semantic"] - g0["semantic"]))
                    dt.append(100 * (g1["total"] - g0["total"]))
            a0, _ = scores_on(ref, keys)
            if ds and None not in (agg["semantic"], a0["semantic"]):
                ds.sort()
                dt.sort()
                lo, hi = int(0.025 * len(ds)), int(0.975 * len(ds)) - 1
                dsem = f"{100 * (agg['semantic'] - a0['semantic']):+.2f} [{ds[lo]:+.2f}, {ds[hi]:+.2f}]"
                dtot = f"{100 * (agg['total'] - a0['total']):+.2f} [{dt[lo]:+.2f}, {dt[hi]:+.2f}]"
        sref = speed.get(a.ref)
        su = f"{sref['T'] / sp['T']:.2f}×" if sp and sref else "—"
        e2e = f"{(sref['T'] + sref['vae']) / (sp['T'] + sp['vae']):.2f}×" if sp and sref else "—"
        lines.append(f"| `{m}` | {sp.get('n', 0)} | {sp.get('T', 0):.2f} | {sp.get('fps', 0):.1f} | {su} | {e2e} | "
                     f"{sp.get('skip', 0):.0%} | {sp.get('le', 0):.0%} | {pct(agg['total'])} | {pct(agg['quality'])} | "
                     f"{pct(agg['semantic'])} | {dsem} | {dtot} | {pct(raw.get('dynamic_degree'))} | "
                     f"{pct(raw.get('multiple_objects'))} | {sp.get('peak')} |")
    missing = [d for d in QUALITY + SEMANTIC if ref is not None and d not in ref]
    if missing:
        lines.append(f"\nPARTIAL scores: no videos for {missing} in this prompt set, so Quality / Semantic / Total "
                     "are averaged over the dimensions present (not comparable to the paper's numbers).")
    # per-dimension table (VBench units x100)
    dims = [d for d in QUALITY + SEMANTIC if any(d in pv[m] for m in methods)]
    lines += ["", "| method | " + " | ".join(dims) + " |", "|" + "---|" * (len(dims) + 1)]
    for m in methods:
        lines.append(f"| `{m}` | " + " | ".join(f"{100 * pv[m][d][0]:.2f}" if d in pv[m] else "—" for d in dims) + " |")
    txt = "\n".join(lines) + "\n"
    (root / "report.md").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
