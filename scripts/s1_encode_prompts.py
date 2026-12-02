"""Precompute UMT5 text embeddings once, so generation never loads T5 (saves ~11 GB).

  python scripts/s1_encode_prompts.py --prompts runs/prompts.json --out runs/embeds
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dr import env  # noqa: E402
from dr.loaders import TextEncoder  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="runs/prompts.json")
    ap.add_argument("--out", default="runs/embeds")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    env.setup()
    prompts = json.load(open(a.prompts))["prompts"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    enc = TextEncoder(torch.device(a.device))
    for p in prompts:
        f = out / f"{p['id']:03d}.pt"
        if f.exists():
            continue
        e = enc([p["text"]]).cpu()
        torch.save(e, f)
        print(f"{f}  {tuple(e.shape)} {e.dtype}")
    print("done")


if __name__ == "__main__":
    main()
