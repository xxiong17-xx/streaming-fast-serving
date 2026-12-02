"""Benchmark report for runs/vbench: VBench (standard, official Total/Quality/Semantic),
VisionReward, boundary warp ratio, with retention against BOTH 14B baselines:
  base14        Krea native, 4 steps + t=0 polish (5 forwards)
  base14_nopol  plain 4 steps (4 forwards)

  python scripts/s4_report.py --root runs/vbench
Writes <root>/report.md
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

DIMS = ["subject_consistency", "background_consistency", "temporal_flickering", "motion_smoothness",
        "dynamic_degree", "aesthetic_quality", "imaging_quality", "object_class", "multiple_objects",
        "human_action", "color", "spatial_relationship", "scene", "appearance_style", "temporal_style",
        "overall_consistency"]
SHORT = dict(subject_consistency="subj", background_consistency="bg", temporal_flickering="flick",
             motion_smoothness="smooth", dynamic_degree="dyn", aesthetic_quality="aesth", imaging_quality="img",
             object_class="obj", multiple_objects="multi", human_action="action", color="color",
             spatial_relationship="spatial", scene="scene", appearance_style="app.style",
             temporal_style="tmp.style", overall_consistency="overall")


def jl(paths):
    out = []
    for p in paths:
        out += [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
    return out


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def f(x, nd=2, pct=False):
    return "—" if x is None else (f"{100 * x:.{nd}f}" if pct else f"{x:.{nd}f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/vbench")
    a = ap.parse_args()
    root = Path(a.root)
    m = root / "metrics"
    vb = json.load(open(m / "vbench_std" / "scores.json")) if (m / "vbench_std" / "scores.json").exists() else {}
    vr = defaultdict(dict)
    for r in jl(sorted(m.glob("visionreward*.jsonl"))):
        vr[r["variant"]][r["prompt"]] = r["score"]
    br = defaultdict(dict)
    for r in jl(sorted(m.glob("flow*.jsonl"))):
        br[r["variant"]][r["prompt"]] = r["boundary_ratio"]
    sec = defaultdict(list)
    for fm in (root / "meta").glob("*/*.json"):
        sec[fm.parent.name].append(json.load(open(fm)).get("sec"))
    variants = sorted(set(vb) | set(vr) | set(br))
    n_prompts = len(json.load(open(root / "prompts.json"))["prompts"])

    def ret(v, base, key):
        b13 = key("base13")
        b, x = key(base), key(v)
        return (x - b13) / (b - b13) if None not in (x, b, b13) and abs(b - b13) > 1e-9 else None
    vbt = lambda v: vb.get(v, {}).get("total")
    vrm = lambda v: mean(vr[v].values()) if vr.get(v) else None

    L = [f"# Benchmark report — `{root}` ({n_prompts} VBench prompts, stratified, 1 sample each)\n",
         "VBench scores are on a prompt subset (8 per dimension), so they are comparable *between rows* "
         "but only roughly to leaderboard numbers (full suite, 5 samples).\n",
         "## Main table\n",
         "| variant | VBench Total | Quality | Semantic | VisionReward | ret. vs base14 (VR / VB) | "
         "ret. vs 4-step (VR / VB) | bnd ratio | bnd / base14 | VR win vs base14 | sim sec/video |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for v in variants:
        s = vb.get(v, {})
        brv, br14 = mean(br[v].values()) if br.get(v) else None, mean(br["base14"].values()) if br.get("base14") else None
        ps = [p for p in vr.get(v, {}) if p in vr.get("base14", {})]
        win = sum(vr[v][p] > vr["base14"][p] for p in ps) / len(ps) if ps and v != "base14" else None
        L.append("| " + " | ".join([
            f"`{v}`", f(s.get("total"), pct=True), f(s.get("quality"), pct=True), f(s.get("semantic"), pct=True),
            f(vrm(v), 4), f"{f(ret(v, 'base14', vrm))} / {f(ret(v, 'base14', vbt))}",
            f"{f(ret(v, 'base14_nopol', vrm))} / {f(ret(v, 'base14_nopol', vbt))}",
            f(brv, 3), f(brv / br14 if None not in (brv, br14) else None),
            f(win), f(mean(sec.get(v, [])), 0)]) + " |")
    L += ["\n## VBench dimensions (raw VBench units ×100)\n",
          "| variant | " + " | ".join(SHORT[d] for d in DIMS) + " |", "|---|" + "---|" * len(DIMS)]
    for v in variants:
        dims = vb.get(v, {}).get("dims", {})
        L.append("| " + " | ".join([f"`{v}`"] + [f(dims.get(d), 1, pct=True) for d in DIMS]) + " |")
    (root / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {root/'report.md'}")


if __name__ == "__main__":
    main()
