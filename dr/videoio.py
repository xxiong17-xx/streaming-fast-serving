import json
from pathlib import Path

import numpy as np
import torch


def to_uint8(video):
    """[T,3,H,W] in [-1,1] -> [T,H,W,3] uint8."""
    v = ((video.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
    return v.permute(0, 2, 3, 1).contiguous().numpy()


def save_mp4(video, path, fps=16):
    import imageio.v2 as imageio
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = to_uint8(video)
    tmp = path.parent / ".partial" / path.name  # a crash never leaves a half-written mp4 among the eval videos
    tmp.parent.mkdir(exist_ok=True)
    w = imageio.get_writer(str(tmp), fps=fps, codec="libx264", quality=None, macro_block_size=8,
                           pixelformat="yuv420p", ffmpeg_params=["-crf", "15", "-preset", "medium"])
    for f in frames:
        w.append_data(f)
    w.close()
    tmp.replace(path)
    try:
        tmp.parent.rmdir()  # keep the variant folder clean for VBench (fails harmlessly if another shard is writing)
    except OSError:
        pass


def read_mp4(path):
    """-> float tensor [T,3,H,W] in [0,1]."""
    import imageio.v2 as imageio
    r = imageio.get_reader(str(path))
    frames = np.stack([f for f in r])
    r.close()
    return torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False))
