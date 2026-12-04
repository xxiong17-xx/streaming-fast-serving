"""Load the planner (Krea Realtime 14B) and renderer (Self-Forcing 1.3B) as fwd.Net objects.

The paper runs both on one 96 GB GPU.  On smaller GPUs the 14B's blocks can be split across
devices (`dev_b="cuda:0,cuda:1"`, `split=20`: blocks 0-19 on the first, 20-39 on the second).
This is plain layer placement (the hidden state hops once per forward), numerically identical.
"""
import torch

from dr import env
from dr.loaders import load_generator, make_scheduler, VAE

from .fwd import Net


def load(dev_s="cuda:0", dev_b="cuda:1", split=None, need_b=True, need_s=True):
    env.setup()
    S = B = None
    if need_s:
        S = Net(load_generator("sf13", torch.device(dev_s)), "S")
    if need_b:
        devs = [torch.device(d) for d in dev_b.split(",")]
        m = load_generator("krea14", devs[0])
        if len(devs) > 1:
            n = len(m.blocks)
            split = split or n // 2
            for i in range(split, n):
                m.blocks[i].to(devs[1])
            torch.cuda.empty_cache()
        B = Net(m, "B")
    return B, S, make_scheduler()


def load_vae(dev):
    return VAE(torch.device(dev), need_encoder=False)
