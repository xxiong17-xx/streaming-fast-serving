"""Join generation stats + flow + VBench + VisionReward, apply the step-2 pass rules.

Pass rules (doc, thresholds adjustable):
  1. quality retention  = (g - base13) / (base14 - base13) on VisionReward  >= --ret  (0.8)
     (base14 = Krea native 4 steps + t=0 polish; "ret. vs 4-step" uses base14_nopol instead, shown only)
  2. boundary warp ratio of g <= --bnd (1.1) x that of base14
  3. dynamic degree of g >= base14's - --dd_tol (0.10)   [flow_mag ratio shown alongside]
All comparisons use the prompts every involved variant has finished (paired).

  python scripts/s2_summarize.py --root runs/step2
Writes <root>/summary.md (send this back) and <root>/summary_per_video.csv
"""
import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

VB = ["subject_consistency", "background_consistency", "motion_smoothness", "aesthetic_quality",
      "imaging_quality", "dynamic_degree"]


def jl(paths):
    rows = []
    for p in paths:
        for l in Path(p).read_text().splitlines():
            if l.strip():
                rows.append(json.loads(l))
    return rows


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def fmt(x, nd=3):
    return "—" if x is None else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/step2")
    ap.add_argument("--ret", type=float, default=0.8)
    ap.add_argument("--bnd", type=float, default=1.1)
    ap.add_argument("--dd_tol", type=float, default=0.10)
    ap.add_argument("--close", type=float, default=0.05, help="|retention diff| treated as 'close' when reading A/B/C")
    a = ap.parse_args()
    root = Path(a.root)
    M = defaultdict(dict)  # (variant, prompt) -> metrics

    for f in (root / "meta").glob("*/*.json"):
        m = json.load(open(f))
        rl = [s["rel_l2"] for s in m.get("slice_stats", [])]
        M[(f.parent.name, int(f.stem))].update(gen_sec=m.get("sec"), dr_rel_l2=mean(rl),
                                               dr_rel_l2_last=rl[-1] if rl else None)
    for r in jl(sorted((root / "metrics").glob("flow*.jsonl"))):
        d = M[(r["variant"], r["prompt"])]
        d.update(warp=r["warp_mse"], bratio=r["boundary_ratio"], flow_mag=r["flow_mag"])
        if r.get("musiq"):
            d.update(musiq_std=r["musiq"]["std"], musiq_drop=r["musiq"]["last_minus_first"], musiq=r["musiq"]["mean"])
    vbf = root / "metrics" / "vbench.jsonl"
    if vbf.exists():
        for r in jl([vbf]):
            M[(r["variant"], r["prompt"])][r["dim"]] = r["score"]
    for r in jl(sorted((root / "metrics").glob("visionreward*.jsonl"))):
        M[(r["variant"], r["prompt"])]["vr"] = r["score"]

    variants = sorted({v for v, _ in M})
    by_v = defaultdict(dict)
    for (v, p), d in M.items():
        by_v[v][p] = d
    cols = ["vr", "warp", "bratio", "flow_mag", "dr_rel_l2", "gen_sec", "musiq_std", "musiq_drop"] + VB

    # per-video CSV
    with open(root / "summary_per_video.csv", "w") as f:
        f.write("variant,prompt," + ",".join(cols) + "\n")
        for (v, p), d in sorted(M.items()):
            f.write(f"{v},{p}," + ",".join("" if d.get(c) is None else f"{d[c]:.5f}" for c in cols) + "\n")

    def paired(v, ref, key):
        ps = [p for p in by_v[v] if p in by_v.get(ref, {}) and by_v[v][p].get(key) is not None
              and by_v[ref][p].get(key) is not None]
        return ps

    def vmean(v, key, ps=None):
        ps = ps if ps is not None else list(by_v[v])
        return mean([by_v[v][p].get(key) for p in ps])

    lines = [f"# Step 2 summary — `{root}`\n"]
    n_max = max((len(by_v[v]) for v in variants), default=0)
    if n_max < 5:
        lines.append(f"> **Pilot ({n_max} prompts):** read only large gaps and the per-prompt paired table; "
                     "a borderline PASS/FAIL here is a reason to add prompts, not a verdict.\n")
    have_vr = any("vr" in d for d in M.values())
    qkey = "vr" if have_vr else "imaging_quality"
    if not have_vr:
        lines.append("> VisionReward missing: retention uses VBench imaging_quality instead (weaker signal).\n")

    # ----------------------------------------------------------- main table
    lines.append("## Per-variant means\n")
    hdr = ["variant", "n", "VisionReward", "retention", "ret. vs 4-step", "bnd ratio", "bnd/base14", "dyn deg", "flow mag",
           "subj", "bg", "smooth", "aesth", "imaging", "‖R−D‖/‖D‖", "PASS"]
    lines.append("| " + " | ".join(hdr) + " |")
    lines.append("|" + "---|" * len(hdr))
    results = {}
    for v in variants:
        ps = [p for p in by_v[v] if all(p in by_v.get(b, {}) for b in ("base13", "base14"))] or list(by_v[v])
        q = vmean(v, qkey, ps)
        q13, q14 = vmean("base13", qkey, ps) if "base13" in by_v else None, vmean("base14", qkey, ps) if "base14" in by_v else None
        ret = (q - q13) / (q14 - q13) if None not in (q, q13, q14) and abs(q14 - q13) > 1e-9 else None
        q4 = vmean("base14_nopol", qkey, ps) if "base14_nopol" in by_v else None
        ret4 = (q - q13) / (q4 - q13) if None not in (q, q13, q4) and abs(q4 - q13) > 1e-9 else None
        br, br14 = vmean(v, "bratio", ps), vmean("base14", "bratio", ps) if "base14" in by_v else None
        brr = br / br14 if None not in (br, br14) else None
        dd, dd14 = vmean(v, "dynamic_degree", ps), vmean("base14", "dynamic_degree", ps) if "base14" in by_v else None
        fm, fm14 = vmean(v, "flow_mag", ps), vmean("base14", "flow_mag", ps) if "base14" in by_v else None
        ok = None
        is_dr = v.startswith(("dr_", "rv_", "d14_"))
        parts = v.split("_")
        serial = (parts[1] in ("A", "A2") or (parts[0] == "d14" and "A" in parts[2:])) if is_dr else False
        # all three rules need their data; a missing metric leaves the verdict blank instead of passing
        if is_dr and not serial and None not in (ret, brr, dd, dd14):
            ok = ret >= a.ret and brr <= a.bnd and dd >= dd14 - a.dd_tol
        results[v] = dict(ret=ret, brr=brr, dd=dd, ok=ok, q=q)
        lines.append("| " + " | ".join([
            f"`{v}`", str(len(ps)), fmt(q, 4), fmt(ret, 2), fmt(ret4, 2), fmt(br), fmt(brr, 2), fmt(dd, 2),
            fmt(fm, 2) + (f" ({fm/fm14:.2f}×)" if fm and fm14 else ""),
            *(fmt(vmean(v, k, ps)) for k in VB[:5]), fmt(vmean(v, "dr_rel_l2", ps)),
            "ref (serial)" if serial else {True: "✅", False: "❌", None: ""}[ok]]) + " |")

    # --------------------------------------------------- reading A / B / C
    lines.append("\n## Reading A / B / C per refine strength\n")
    for ts in (625, 833, 937):
        r = {c: results.get(f"dr_{c}_t{ts}") for c in "ABC"}
        if not all(r.values()) or any(x["ret"] is None for x in r.values()):
            continue
        rA, rB, rC = (r[c]["ret"] for c in "ABC")
        msg = []
        if abs(rC - rA) <= a.close:
            msg.append("C ≈ A → the draft does not need to wait for refined slices (simplest system).")
        elif abs(rB - rA) <= a.close:
            msg.append("C clearly worse, B ≈ A → the one-slice-late sync in the original plan is needed.")
        else:
            msg.append("B also clearly worse than A → at this refine strength the two models cannot run in parallel.")
        lines.append(f"- **t*={ts}** (14B steps {dict(((625,1),(833,2),(937,3)))[ts]}): retention A/B/C = "
                     f"{rA:.2f} / {rB:.2f} / {rC:.2f}; boundary A/B/C = "
                     + " / ".join(fmt(r[c]['brr'], 2) for c in "ABC") + ". " + " ".join(msg))
    passing = [v for v, x in results.items() if x["ok"]]
    if passing and all(v.split("_")[2] == "t937" for v in passing if v.startswith("dr_")):
        lines.append("- Only t*=937 (3 steps) passes → little room for speedup.")
    lines.append(f"\n**Passing groups:** {', '.join('`'+v+'`' for v in passing) or 'none'}\n")

    # ------------------------------------------------ paired detail vs base14
    lines.append("## Paired vs base14 (per prompt)\n")
    lines.append(f"| variant | n | mean Δ{qkey} | win rate | worst Δ |")
    lines.append("|---|---|---|---|---|")
    for v in variants:
        if v == "base14" or "base14" not in by_v:
            continue
        ps = paired(v, "base14", qkey)
        if not ps:
            continue
        diffs = [by_v[v][p][qkey] - by_v["base14"][p][qkey] for p in ps]
        lines.append(f"| `{v}` | {len(ps)} | {mean(diffs):+.4f} | {sum(d > 0 for d in diffs)/len(diffs):.2f} | "
                     f"{min(diffs):+.4f} |")

    if any("musiq_std" in d for d in M.values()):
        lines.append("\n## Long-stream drift (MUSIQ per 2 s clip)\n")
        lines.append("| variant | n | mean | std over clips | last − first |")
        lines.append("|---|---|---|---|---|")
        for v in variants:
            if vmean(v, "musiq_std") is not None:
                lines.append(f"| `{v}` | {len(by_v[v])} | {fmt(vmean(v,'musiq'))} | {fmt(vmean(v,'musiq_std'),4)} | "
                             f"{fmt(vmean(v,'musiq_drop'),4)} |")

    (root / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {root/'summary.md'} and {root/'summary_per_video.csv'}")


if __name__ == "__main__":
    main()
