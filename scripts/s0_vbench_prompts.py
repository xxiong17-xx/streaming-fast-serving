"""Stratified subset of the official VBench prompt suite (946 prompts, 16 dimensions).

Generation uses the Wan-extended prompts that ship with Self-Forcing
(prompts/vbench/all_dimension_extended.txt, line-aligned with all_dimension.txt), as in the
Self-Forcing / LongLive VBench protocol; videos are named by the original short prompt so VBench's
standard mode can find them.  Picks --k prompts per dimension (prompts that cover several
dimensions count for each), deduplicates identical prompts, and writes a filtered
VBench_full_info.json so the standard-mode evaluation only expects the selected prompts.

  python scripts/s0_vbench_prompts.py --k 8          # -> 88 prompts, 8 per dimension
Writes runs/vbench/prompts.json and runs/vbench/full_info_subset.json
"""
import argparse
import collections
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dr import env  # noqa: E402


def find_full_info(arg):
    if arg:
        return Path(arg)
    try:
        import vbench
        base = Path(vbench.__file__).parent
        for c in [base / "VBench_full_info.json", base.parent / "VBench_full_info.json"]:
            if c.exists():
                return c
    except ImportError:
        pass
    raise SystemExit("VBench_full_info.json not found: pass --full_info (curl -sSLO "
                     "https://raw.githubusercontent.com/Vchitect/VBench/master/vbench/VBench_full_info.json)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=8, help="prompts per VBench dimension")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--full_info", default=None)
    ap.add_argument("--src_dir", default=str(env.SF_DIR / "prompts" / "vbench"))
    ap.add_argument("--out_dir", default="runs/vbench")
    a = ap.parse_args()

    info = json.load(open(find_full_info(a.full_info)))
    short = [l.rstrip("\n") for l in open(Path(a.src_dir) / "all_dimension.txt", encoding="utf-8")]
    ext = [l.rstrip("\n") for l in open(Path(a.src_dir) / "all_dimension_extended.txt", encoding="utf-8")]
    assert len(info) == len(short) == len(ext), (len(info), len(short), len(ext))
    assert all(s == e["prompt_en"] for s, e in zip(short, info)), "prompt files not aligned with VBench_full_info"

    dims = sorted({d for e in info for d in e["dimension"]})
    rng = random.Random(a.seed)
    sel = set()
    for dim in dims:  # fixed order + seed -> reproducible; reuse already-picked multi-dimension prompts
        idx = [i for i, e in enumerate(info) if dim in e["dimension"]]
        have = [i for i in idx if i in sel]
        rest = [i for i in idx if i not in sel]
        rng.shuffle(rest)
        sel.update(rest[: max(0, a.k - len(have))])
    # one video per unique short prompt (2 prompts appear twice in the suite with different dimensions)
    by_prompt = collections.OrderedDict()
    for i in sorted(sel):
        by_prompt.setdefault(info[i]["prompt_en"], i)
    prompts = []
    for pid, (p, i) in enumerate(by_prompt.items()):
        dimset = sorted({d for j, e in enumerate(info) if e["prompt_en"] == p and j in sel for d in e["dimension"]})
        prompts.append(dict(id=pid, src_line=i, prompt_en=p, dimension=dimset, text=ext[i]))
    keep = set(by_prompt)
    subset = [e for e in info if e["prompt_en"] in keep]
    cnt = collections.Counter(d for e in subset for d in e["dimension"])

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "prompts.json").write_text(json.dumps(dict(source="VBench all_dimension (+Self-Forcing extended)",
                                                      k=a.k, seed=a.seed, prompts=prompts, long_ids=[]),
                                                 indent=1, ensure_ascii=False))
    (out / "full_info_subset.json").write_text(json.dumps(subset, indent=1, ensure_ascii=False))
    print(f"{len(prompts)} prompts; per dimension: {dict(sorted(cnt.items()))}")
    print(f"wrote {out/'prompts.json'} and {out/'full_info_subset.json'}")


if __name__ == "__main__":
    main()
