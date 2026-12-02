"""VBench standard mode (all 16 dimensions) on the stratified prompt subset, plus the official
Quality / Semantic / Total aggregation (normalisation + weights from VBench scripts/constant.py).

Run in the eval env (dreval).  The 4 GRiT dimensions (object_class, multiple_objects, color,
spatial_relationship) need detectron2:
  pip install 'git+https://github.com/facebookresearch/detectron2.git'
Each (variant, dimension) is evaluated separately and cached, so a missing dependency only
blanks that dimension and a rerun resumes.

  python scripts/s4_vbench_std.py --root runs/vbench [--variants ...] [--dims ...]
Writes <root>/metrics/vbench_std/<variant>__<dim>_eval_results.json and <root>/metrics/vbench_std/scores.json
"""
import argparse
import json
import os
import sys
import traceback
from pathlib import Path

# --- VBench scripts/constant.py (Vchitect/VBench master) ---------------------------------
NORMALIZE = {
    "subject_consistency": (0.1462, 1.0), "background_consistency": (0.2615, 1.0),
    "temporal_flickering": (0.6293, 1.0), "motion_smoothness": (0.706, 0.9975),
    "dynamic_degree": (0.0, 1.0), "aesthetic_quality": (0.0, 1.0), "imaging_quality": (0.0, 1.0),
    "object_class": (0.0, 1.0), "multiple_objects": (0.0, 1.0), "human_action": (0.0, 1.0),
    "color": (0.0, 1.0), "spatial_relationship": (0.0, 1.0), "scene": (0.0, 0.8222),
    "appearance_style": (0.0009, 0.2855), "temporal_style": (0.0, 0.364), "overall_consistency": (0.0, 0.364)}
WEIGHT = {k: (0.5 if k == "dynamic_degree" else 1.0) for k in NORMALIZE}
QUALITY = ["subject_consistency", "background_consistency", "temporal_flickering", "motion_smoothness",
           "aesthetic_quality", "imaging_quality", "dynamic_degree"]
SEMANTIC = ["object_class", "multiple_objects", "human_action", "color", "spatial_relationship", "scene",
            "appearance_style", "temporal_style", "overall_consistency"]
Q_W, S_W = 4, 1


def aggregate(raw):
    """raw: dim -> mean score (VBench units). Returns normalised group scores (None if a dim is missing)."""
    norm = {d: (raw[d] - lo) / (hi - lo) * WEIGHT[d] for d, (lo, hi) in NORMALIZE.items() if raw.get(d) is not None}

    def group(ds):
        if any(d not in norm for d in ds):
            return None
        return sum(norm[d] for d in ds) / sum(WEIGHT[d] for d in ds)
    q, s = group(QUALITY), group(SEMANTIC)
    tot = (q * Q_W + s * S_W) / (Q_W + S_W) if None not in (q, s) else None
    return dict(quality=q, semantic=s, total=tot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/vbench")
    ap.add_argument("--variants", nargs="*", default=None)
    ap.add_argument("--dims", nargs="*", default=QUALITY + SEMANTIC)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    import torch
    from vbench import VBench

    root = Path(a.root)
    prompts = json.load(open(root / "prompts.json"))["prompts"]
    full_info = str((root / "full_info_subset.json").resolve())
    out = root / "metrics" / "vbench_std"
    out.mkdir(parents=True, exist_ok=True)
    variants = sorted(p.name for p in (root / "videos").iterdir() if p.is_dir())
    if a.variants:
        variants = [v for v in variants if v in a.variants]
    bench = None
    for v in variants:
        # VBench standard naming: "<original short prompt>-<sample idx>.mp4"
        link = root / "vbench_links" / v
        link.mkdir(parents=True, exist_ok=True)
        n = 0
        for p in prompts:
            src = (root / "videos" / v / f"{p['id']:03d}.mp4").resolve()
            dst = link / f"{p['prompt_en']}-0.mp4"
            if src.exists():
                n += 1
                if not dst.exists():
                    os.symlink(src, dst)
        if n < len(prompts):
            print(f"[vbench_std] {v}: only {n}/{len(prompts)} videos -- skipped (finish generation first)")
            continue
        for dim in a.dims:
            res = out / f"{v}__{dim}_eval_results.json"
            if res.exists():
                continue
            print(f"[vbench_std] {v} / {dim}", flush=True)
            if bench is None:
                bench = VBench(torch.device(a.device), full_info, str(out))
            try:
                bench.evaluate(videos_path=str(link), name=f"{v}__{dim}", dimension_list=[dim],
                               local=False, read_frame=False, mode="vbench_standard")
            except Exception:
                traceback.print_exc()
                print(f"[vbench_std] {v} / {dim} FAILED (left blank; fix the dependency and rerun)")
    # ---------------------------------------------------------------- aggregate everything on disk
    scores = {}
    for f in sorted(out.glob("*__*_eval_results.json")):
        v, dim = f.name[: -len("_eval_results.json")].split("__", 1)
        r = json.load(open(f))
        if dim in r:
            scores.setdefault(v, {"dims": {}})["dims"][dim] = float(r[dim][0])
    for v, s in scores.items():
        s.update(aggregate(s["dims"]))
    (out / "scores.json").write_text(json.dumps(scores, indent=1))
    hdr = ["variant", "Total", "Quality", "Semantic"] + QUALITY + SEMANTIC
    print("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr))
    pct = lambda x: "—" if x is None else f"{100 * x:.2f}"
    for v, s in scores.items():
        print("| " + " | ".join([f"`{v}`", pct(s["total"]), pct(s["quality"]), pct(s["semantic"])]
                                + [pct(s["dims"].get(d)) for d in QUALITY + SEMANTIC]) + " |")
    print(f"wrote {out/'scores.json'}")


if __name__ == "__main__":
    main()
