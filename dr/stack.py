"""Load generators + engines + VAE according to a layout."""
import json
from pathlib import Path

import torch

from . import env
from .engine import SliceEngine
from .loaders import load_generator, make_scheduler, VAE


def gib(x):
    return x / 2**30


def mem_report(dev):
    dev = torch.device(dev)
    if dev.type != "cuda":
        return {}
    return dict(alloc_gib=round(gib(torch.cuda.memory_allocated(dev)), 2),
                peak_gib=round(gib(torch.cuda.max_memory_allocated(dev)), 2),
                reserved_gib=round(gib(torch.cuda.memory_reserved(dev)), 2),
                total_gib=round(gib(torch.cuda.get_device_properties(dev).total_memory), 2))


def build(dev13=None, dev14=None, max13=12, max14=9, dev_vae=None, need_encoder=True):
    env.setup()
    e13 = e14 = None
    if dev13 is not None:
        m13 = load_generator("sf13", torch.device(dev13))
        e13 = SliceEngine(m13, make_scheduler(), max13, "sf13", torch.device(dev13))
        print(f"[stack] sf13 on {dev13}, KV {gib(e13.kv_bytes()):.2f} GiB ({max13} frames)")
    if dev14 is not None:
        m14 = load_generator("krea14", torch.device(dev14))
        e14 = SliceEngine(m14, make_scheduler(), max14, "krea14", torch.device(dev14))
        print(f"[stack] krea14 on {dev14}, KV {gib(e14.kv_bytes()):.2f} GiB ({max14} frames)")
    dv = dev_vae or dev13 or dev14
    vae = VAE(torch.device(dv), need_encoder=need_encoder)
    return e13, e14, vae


def load_embeds(embed_dir, pid):
    return torch.load(Path(embed_dir) / f"{pid:03d}.pt", map_location="cpu")


def load_prompts(path):
    return json.load(open(path))
