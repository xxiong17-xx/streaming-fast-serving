"""Optical-flow metrics (RAFT-large, torchvision) + long-stream imaging-quality drift.

Per video:
  warp_mse        mean warp error over all adjacent frame pairs.  Frame t is
                  compared with frame t-1 warped by the backward flow; occluded
                  pixels (forward-backward check, Sundaram et al.) are masked.
                  Units: MSE on 0-255 RGB.  Lower = smoother.
  warp_boundary   mean warp error over pairs that cross a slice boundary
                  (pixel frames 8|9, 20|21, ...: slice 0 = 9 frames, then 12)
  warp_internal   same over pairs inside a slice
  boundary_ratio  warp_boundary / warp_internal  (~1 => no visible seam)
  flow_mag        mean |flow| in pixels/frame (continuous motion amount, a more
                  sensitive companion to VBench's binary dynamic_degree)
With --musiq: imaging quality (MUSIQ-SPAQ, as VBench, longer side resized to 512)
averaged per 2-second clip; reports per-clip scores, their std and last-first.

  python scripts/s2_eval_flow.py --root runs/step2 [--musiq] [--variants ...]
Writes <root>/metrics/flow.jsonl (resumable).
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dr.videoio import read_mp4  # noqa: E402

FPS = 16


def boundary_pairs(T):
    """indices j such that (j, j+1) crosses a slice boundary."""
    return [j for j in range(8, T - 1, 12)]


def backwarp(img, flow):
    """img [B,C,H,W], flow [B,2,H,W] (pixels): sample img at p + flow(p)."""
    B, _, H, W = img.shape
    yy, xx = torch.meshgrid(torch.arange(H, device=img.device), torch.arange(W, device=img.device), indexing="ij")
    x = xx[None] + flow[:, 0]
    y = yy[None] + flow[:, 1]
    grid = torch.stack([2 * x / (W - 1) - 1, 2 * y / (H - 1) - 1], dim=-1)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=True)


class Raft:
    def __init__(self, device):
        from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
        self.m = raft_large(weights=Raft_Large_Weights.DEFAULT).eval().to(device)
        self.dev = device

    @torch.no_grad()
    def __call__(self, a, b):
        """a,b [B,3,H,W] in [0,1] -> flow a->b [B,2,H,W]."""
        return self.m(a * 2 - 1, b * 2 - 1, num_flow_updates=12)[-1]


@torch.no_grad()
def flow_metrics(video, raft, bs=6):
    v = video.to(raft.dev)  # [T,3,H,W] 0..1
    T = v.shape[0]
    errs, mags = [], []
    for s in range(0, T - 1, bs):
        e = min(s + bs, T - 1)
        prev, cur = v[s:e], v[s + 1:e + 1]
        fb = raft(cur, prev)   # for pixels of cur: where they are in prev
        ff = raft(prev, cur)
        warped = backwarp(prev, fb)
        ff_w = backwarp(ff, fb)
        lhs = (fb + ff_w).pow(2).sum(1)
        rhs = 0.01 * (fb.pow(2).sum(1) + ff_w.pow(2).sum(1)) + 0.5
        mask = (lhs <= rhs).float()
        se = ((cur - warped) * 255).pow(2).mean(1)
        errs += ((se * mask).sum((1, 2)) / mask.sum((1, 2)).clamp_min(1)).tolist()
        mags += ff.norm(dim=1).mean((1, 2)).tolist()
    bset = set(boundary_pairs(T))
    b = [x for j, x in enumerate(errs) if j in bset]
    i = [x for j, x in enumerate(errs) if j not in bset]
    mean = lambda xs: sum(xs) / max(len(xs), 1)
    return dict(warp_mse=mean(errs), warp_boundary=mean(b), warp_internal=mean(i),
                boundary_ratio=mean(b) / max(mean(i), 1e-8), flow_mag=mean(mags),
                n_pairs=len(errs), n_boundary=len(b), per_pair=[round(x, 3) for x in errs])


class Musiq:
    def __init__(self, device):
        import pyiqa
        self.m = pyiqa.create_metric("musiq-spaq", device=device, as_loss=False)
        self.dev = device

    @torch.no_grad()
    def clip_scores(self, video, clip_frames=2 * FPS, stride=2):
        T, _, H, W = video.shape
        s = 512 / max(H, W)
        out = []
        for c0 in range(0, T - clip_frames + 1, clip_frames):
            fr = video[c0:c0 + clip_frames:stride].to(self.dev)
            if s < 1:
                fr = F.interpolate(fr, size=(round(H * s), round(W * s)), mode="bilinear", antialias=True)
            out.append(float(torch.cat([self.m(fr[k:k + 8]).flatten() for k in range(0, fr.shape[0], 8)]).mean()) / 100)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/step2")
    ap.add_argument("--variants", nargs="*", default=None)
    ap.add_argument("--musiq", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    a = ap.parse_args()
    root = Path(a.root)
    out = root / "metrics" / (f"flow.{a.shard}.jsonl" if a.num_shards > 1 else "flow.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    for f in (root / "metrics").glob("flow*.jsonl"):
        for l in f.read_text().splitlines():
            r = json.loads(l)
            done.add((r["variant"], r["prompt"], r.get("musiq") is not None or not a.musiq))
    vids = sorted((root / "videos").glob("*/*.mp4"))
    if a.variants:
        vids = [p for p in vids if p.parent.name in a.variants]
    vids = [p for k, p in enumerate(vids) if k % a.num_shards == a.shard]
    raft = Raft(a.device)
    musiq = Musiq(a.device) if a.musiq else None
    with open(out, "a") as fo:
        for p in vids:
            key = (p.parent.name, int(p.stem), True)
            if key in done:
                continue
            video = read_mp4(p)
            r = dict(variant=p.parent.name, prompt=int(p.stem), T=video.shape[0], **flow_metrics(video, raft))
            if musiq:
                cs = musiq.clip_scores(video)
                m = sum(cs) / len(cs)
                r["musiq"] = dict(clips=[round(x, 4) for x in cs], mean=m,
                                  std=(sum((x - m) ** 2 for x in cs) / len(cs)) ** 0.5,
                                  last_minus_first=cs[-1] - cs[0])
            fo.write(json.dumps(r) + "\n")
            fo.flush()
            print(f"{r['variant']:24s} p{r['prompt']:03d} warp={r['warp_mse']:.2f} ratio={r['boundary_ratio']:.3f} "
                  f"flow={r['flow_mag']:.2f}" + (f" musiq_std={r['musiq']['std']:.4f}" if musiq else ""), flush=True)


if __name__ == "__main__":
    main()
