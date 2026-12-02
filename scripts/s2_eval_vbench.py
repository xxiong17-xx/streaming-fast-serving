"""VBench quality dimensions in custom-input mode (no prompt suite needed):
subject_consistency, background_consistency, motion_smoothness,
aesthetic_quality, imaging_quality, dynamic_degree.

Run inside the eval env (setup/install_eval.sh).  One VBench call per variant folder.
  python scripts/s2_eval_vbench.py --root runs/step2 [--variants ...] [--device cuda:0]
Writes <root>/metrics/vbench/<variant>_eval_results.json and <root>/metrics/vbench.jsonl
"""
import argparse
import json
import os
import sys
from pathlib import Path

DIMS = ["subject_consistency", "background_consistency", "motion_smoothness",
        "aesthetic_quality", "imaging_quality", "dynamic_degree"]


def find_full_info():
    import vbench
    base = Path(vbench.__file__).parent
    for c in [base / "VBench_full_info.json", base.parent / "VBench_full_info.json"]:
        if c.exists():
            return str(c)
    return str(base / "VBench_full_info.json")


def covered(res_file):
    """prompt stems scored in an existing VBench results file (all dims must agree)."""
    res = json.load(open(res_file))
    sets = [{Path(it.get("video_path", "")).stem for it in val[1]} for val in res.values()
            if isinstance(val, list) and len(val) > 1]
    return set.intersection(*sets) if sets else set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/step2")
    ap.add_argument("--variants", nargs="*", default=None)
    ap.add_argument("--dims", nargs="*", default=DIMS)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    import torch
    from vbench import VBench

    root = Path(a.root)
    vdir = root / "metrics" / "vbench"
    vdir.mkdir(parents=True, exist_ok=True)
    variants = sorted(p.name for p in (root / "videos").iterdir() if p.is_dir())
    if a.variants:
        variants = [v for v in variants if v in a.variants]
    bench = None
    for v in variants:
        res_file = vdir / f"{v}_eval_results.json"
        if res_file.exists() and covered(res_file) != {p.stem for p in (root / "videos" / v).glob("*.mp4")}:
            print(f"[vbench] {v}: new videos since last run -> re-evaluating the folder")
            res_file.unlink()
        if not res_file.exists():
            print(f"[vbench] {v}")
            if bench is None:
                bench = VBench(torch.device(a.device), find_full_info(), str(vdir))
            bench.evaluate(videos_path=str(root / "videos" / v), name=v, dimension_list=a.dims,
                           mode="custom_input", local=False, read_frame=False)
    # rebuild vbench.jsonl from EVERY variant's results file on disk (not just the ones
    # evaluated in this call), so a --variants run never drops earlier variants
    rows = []
    for res_file in sorted(vdir.glob("*_eval_results.json")):
        v = res_file.name[: -len("_eval_results.json")]
        res = json.load(open(res_file))
        for dim, val in res.items():
            per = val[1] if isinstance(val, list) and len(val) > 1 else []
            for item in per:
                vp = item.get("video_path", "")
                score = item.get("video_results")
                if isinstance(score, bool):
                    score = float(score)
                rows.append(dict(variant=v, prompt=int(Path(vp).stem), dim=dim, score=score))
    with open(root / "metrics" / "vbench.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {root/'metrics'/'vbench.jsonl'} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
