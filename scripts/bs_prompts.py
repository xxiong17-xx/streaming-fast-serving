"""BIGSMALL reproduction, step 0: prompt sets.

  vbench  : the VBench suite (946 lines, 944 unique prompts; the paper's seed-0 ablations have 944
            videos), generated from the Wan-extended prompts released with Self-Forcing, named by
            the original short prompt for VBench's standard mode.
  heldout : prompts for calibrating tau and the late-exit threshold.  The paper says only
            "heldout prompts" (NOT STATED which); we take MovieGenVideoBench_extended (Self-Forcing
            release), which does not overlap VBench.

  python scripts/bs_prompts.py --out runs/bigsmall [--n_heldout 32]
  python scripts/s1_encode_prompts.py --prompts runs/bigsmall/vbench/prompts.json  --out runs/bigsmall/vbench/embeds
  python scripts/s1_encode_prompts.py --prompts runs/bigsmall/heldout/prompts.json --out runs/bigsmall/heldout/embeds
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dr import env  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/bigsmall")
    ap.add_argument("--n_heldout", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    src = env.SF_DIR / "prompts"
    short = [l.rstrip("\n") for l in open(src / "vbench" / "all_dimension.txt", encoding="utf-8")]
    ext = [l.rstrip("\n") for l in open(src / "vbench" / "all_dimension_extended.txt", encoding="utf-8")]
    assert len(short) == len(ext) == 946
    seen, prompts = set(), []
    for s, e in zip(short, ext):
        if s in seen:
            continue
        seen.add(s)
        prompts.append(dict(id=len(prompts), prompt_en=s, text=e))
    out = Path(a.out)
    (out / "vbench").mkdir(parents=True, exist_ok=True)
    (out / "vbench" / "prompts.json").write_text(json.dumps(dict(source="VBench all_dimension (+Self-Forcing extended)",
                                                                 prompts=prompts), indent=1, ensure_ascii=False))
    mg = [l.strip() for l in open(src / "MovieGenVideoBench_extended.txt", encoding="utf-8") if l.strip()]
    rng = random.Random(a.seed)
    ids = sorted(rng.sample(range(len(mg)), a.n_heldout))
    held = [dict(id=i, prompt_en=f"moviegen_{j:04d}", text=mg[j]) for i, j in enumerate(ids)]
    (out / "heldout").mkdir(parents=True, exist_ok=True)
    (out / "heldout" / "prompts.json").write_text(json.dumps(dict(source="MovieGenVideoBench_extended", lines=ids,
                                                                  prompts=held), indent=1, ensure_ascii=False))
    print(f"vbench: {len(prompts)} unique prompts; heldout: {len(held)} prompts -> {out}")


if __name__ == "__main__":
    main()
