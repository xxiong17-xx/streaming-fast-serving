"""Decode the saved draft latents (D) of finished runs and write
  <root>/videos_draft/<variant>/<pid>.mp4      the draft stream alone
  <root>/videos_sbs/<variant>/<pid>.mp4        side by side: draft | final | base14
No generation, only the VAE (~1 GB GPU memory, about a minute per variant).
For dr_* variants D is the 1.3B draft; for rv_* it is the 14B's x0 after k steps.

  python scripts/s2_decode_drafts.py --root runs/step2 --variants dr_B_t625 dr_A_t833
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dr import env  # noqa: E402
from dr.loaders import VAE  # noqa: E402
from dr.sim import PixelStream  # noqa: E402
from dr.videoio import save_mp4, read_mp4  # noqa: E402


def decode(vae, lat):
    ps = PixelStream(vae)
    for i in range(lat.shape[1] // 3):
        ps.push(lat[:, 3 * i:3 * i + 3].to(vae.device))
    return ps.video()  # [T,3,H,W] in [-1,1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/step2")
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    env.setup()
    root = Path(a.root)
    vae = VAE(torch.device(a.device), need_encoder=False)
    for v in a.variants:
        files = sorted((root / "latents" / v).glob("*.pt"))
        if not files:
            print(f"[drafts] {v}: no latents under {root/'latents'/v}")
            continue
        for f in files:
            d = torch.load(f, map_location="cpu")
            if d.get("D") is None:
                print(f"[drafts] {v}/{f.stem}: no draft stored")
                continue
            D = decode(vae, d["D"])
            save_mp4(D, root / "videos_draft" / v / f"{f.stem}.mp4")
            R = read_mp4(root / "videos" / v / f"{f.stem}.mp4") * 2 - 1
            b = root / "videos" / "base14" / f"{f.stem}.mp4"
            B = read_mp4(b) * 2 - 1 if b.exists() else torch.zeros_like(R)
            T = min(D.shape[0], R.shape[0], B.shape[0])
            sbs = torch.cat([D[:T].float(), R[:T], B[:T]], dim=3)  # draft | final | base14
            save_mp4(sbs, root / "videos_sbs" / v / f"{f.stem}.mp4")
            print(f"[drafts] {v}/{f.stem}: draft + side-by-side written")


if __name__ == "__main__":
    main()
