"""Pick a small, balanced prompt set from MovieGenVideoBench_extended.txt
(shipped with the Self-Forcing repo): slow motion / fast motion / camera motion.

Keyword heuristics only -- open prompts.json afterwards and swap anything that
does not fit its category.

Pilot (default): 3 prompts, one per category; the first one is also the long-stream prompt.
  python scripts/s0_select_prompts.py
Expanding later keeps the same first prompts (the pick order is prefix-stable), so
everything already generated/evaluated is reused:
  python scripts/s0_select_prompts.py --n 15 --n_long 4
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dr import env  # noqa: E402

CAM = re.compile(r"\b(camera (?:pans?|tracks?|follows?|moves?|zooms?|glides?|sweeps?|orbits?|circles?|rotates?|tilts?|"
                 r"dollies|pulls back|pushes in)|panning|tracking shot|drone|aerial|zoom(?:s|ing)? (?:in|out)|dolly|"
                 r"orbit(?:ing)?|sweeping shot|handheld)\b", re.I)
FAST = re.compile(r"\b(run(?:s|ning)?|sprint\w*|rac(?:e|es|ing)|danc\w+|jump\w*|leap\w*|crash\w*|explo\w+|splash\w*|"
                  r"gallop\w*|rapid\w*|fast|quick\w*|speed\w*|chas\w+|fight\w*|spin\w*|surf(?:s|er|ers|ing)?|skat\w+|flip\w*|"
                  r"bounc\w+|swirl\w*|rush\w*)\b", re.I)
SLOW = re.compile(r"\b(slow(?:ly)?|gentl[ey]|calm\w*|serene|still|drift\w*|peaceful|tranquil|sway\w*|float\w*)\b", re.I)

PILOT = {  # MovieGenVideoBench_extended.txt 里的行号 -> 该行开头文字（用来核对）
    "slow": (737, "A single ice cube, pristine and clear"),
    "fast": (64, "A cinematic scene from a classic western movie, featuring a rugged man riding a powerful horse"),
    "camera": (89, "An FPV drone shot capturing a majestic castle"),
}

def category(p):
    """camera: an explicit camera-move phrase; fast: >=2 distinct fast-motion words
    and no slow word; slow: a slow word and no fast word."""
    fast = {m.lower() for m in FAST.findall(p)}
    slow = {m.lower() for m in SLOW.findall(p)}
    if CAM.search(p):
        return "camera"
    if len(fast) >= 2 and not slow:
        return "fast"
    if slow and not fast:
        return "slow"
    return None


def why(p):
    return ",".join(sorted({m.group(0).lower() for r in (CAM, FAST, SLOW) for m in r.finditer(p)}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(env.SF_DIR / "prompts" / "MovieGenVideoBench_extended.txt"))
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--n_long", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/prompts.json")
    a = ap.parse_args()

    lines = [l.strip() for l in open(a.src, encoding="utf-8") if l.strip()]
    picks = []
    # 手挑的试跑 prompt（id 0-2），每个类别一条
    for c, (i, head) in PILOT.items():
        assert lines[i].startswith(head), f"prompt file changed: line {i} is not the expected {c} prompt"
        picks.append(dict(id=len(picks), src_line=i, cat=c, keywords=why(lines[i]), text=lines[i]))
    used = {p["src_line"] for p in picks}
    pools = {"slow": [], "fast": [], "camera": []}
    for i, p in enumerate(lines):
        c = category(p)
        if c and i not in used:
            pools[c].append((i, p))
    rng = random.Random(a.seed)
    cats = ["slow", "fast", "camera"]
    for k in range(len(picks), a.n):  # --n > 3 时随机补充，按类别轮流抽
        c = cats[k % 3]
        j = rng.randrange(len(pools[c]))
        i, p = pools[c].pop(j)
        picks.append(dict(id=len(picks), src_line=i, cat=c, keywords=why(p), text=p))
    picks = picks[: a.n]
    # 长流测试优先用无人机那条（id 2）
    order = [2, 0, 1] + list(range(3, len(picks)))
    long_ids = [k for k in order if k < len(picks)][: a.n_long]
    out = dict(source=a.src, seed=a.seed, prompts=picks, long_ids=long_ids)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for p in picks:
        print(f"[{p['id']:02d}] {p['cat']:6s} ({p['keywords']}) {p['text'][:90]}...")
    print(f"long-stream prompts: {long_ids}\nwrote {a.out}")


if __name__ == "__main__":
    main()
