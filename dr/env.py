"""Environment setup: put the Krea realtime-video code on sys.path, pick the
attention backend, and patch two things in that code base.

All model code (CausalWanModel, VAE, T5, FlowMatchScheduler) comes from
krea-ai/realtime-video, which is itself a fork of Self-Forcing.  Its inference
path is identical to Self-Forcing's for the parts we use (checked by diff), so
both the 1.3B Self-Forcing checkpoint and the Krea 14B checkpoint run on it.

Patches:
  1. `wan/__init__.py` imports the full Wan T2V/I2V pipelines; we stub the
     package so only the submodules we need are imported.
  2. `wan/modules/attention.py` only imports `flash_attn_func` inside the
     FlashAttention-3 try-block, so on an FA2-only machine (A6000) its
     flash path raises NameError.  We choose the backend explicitly:
       DR_ATTN=sdpa  (default)  PyTorch SDPA, exact, no extra install
       DR_ATTN=fa2              flash-attn 2
       DR_ATTN=sage             SageAttention (approximate, Krea's choice
                                for non-B200 GPUs)
"""
import os
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KREA_DIR = Path(os.environ.get("KREA_DIR", ROOT / "third_party" / "krea_rt")).resolve()
SF_DIR = Path(os.environ.get("SF_DIR", ROOT / "third_party" / "self_forcing")).resolve()
WAN13_DIR = Path(os.environ.get("WAN13_DIR", ROOT / "weights" / "Wan2.1-T2V-1.3B")).resolve()
SF_CKPT = Path(os.environ.get("SF_CKPT", ROOT / "weights" / "self_forcing" / "checkpoints" / "self_forcing_dmd.pt")).resolve()
KREA_CKPT = Path(os.environ.get("KREA_CKPT", ROOT / "weights" / "krea" / "krea-realtime-video-14b.safetensors")).resolve()
TAE_CKPT = Path(os.environ.get("TAE_CKPT", ROOT / "weights" / "taehv" / "taew2_1.pth")).resolve()

_DONE = False


def setup(attn: str | None = None):
    global _DONE
    if _DONE:
        return
    attn = (attn or os.environ.get("DR_ATTN", "sdpa")).lower()
    if attn != "sage":
        os.environ["DISABLE_SAGEATTENTION"] = "1"
    if not (KREA_DIR / "wan").is_dir():
        raise RuntimeError(f"Krea repo not found at {KREA_DIR}; run setup/install_gen.sh or set KREA_DIR")
    if str(KREA_DIR) not in sys.path:
        sys.path.insert(0, str(KREA_DIR))

    # 1. stub the `wan` package (skip wan/__init__.py)
    #    and `wan/modules/__init__.py` (its t5 import calls torch.cuda at import time)
    if "wan" not in sys.modules:
        pkg = types.ModuleType("wan")
        pkg.__path__ = [str(KREA_DIR / "wan")]
        sys.modules["wan"] = pkg
        sub = types.ModuleType("wan.modules")
        sub.__path__ = [str(KREA_DIR / "wan" / "modules")]
        sys.modules["wan.modules"] = sub
        pkg.modules = sub

    # 2. attention backend
    import torch
    import wan.modules.attention as A
    import wan.modules.model as M
    if attn == "sdpa":
        A.SAGEATTN_AVAILABLE = False
        A.FLASH_ATTN_2_AVAILABLE = False
        A.FLASH_ATTN_3_AVAILABLE = False
        M.SAGEATTN_AVAILABLE = False
        M.FLASH_ATTN_2_AVAILABLE = False
        M.FLASH_ATTN_3_AVAILABLE = False
    elif attn == "fa2":
        from flash_attn import flash_attn_func  # noqa: F401
        A.flash_attn_func = flash_attn_func
        A.SAGEATTN_AVAILABLE = False
        A.FLASH_ATTN_2_AVAILABLE = True
        A.FLASH_ATTN_3_AVAILABLE = False
        M.SAGEATTN_AVAILABLE = False
        M.FLASH_ATTN_2_AVAILABLE = True
        M.FLASH_ATTN_3_AVAILABLE = False
    elif attn == "sage":
        if not A.SAGEATTN_AVAILABLE:
            raise RuntimeError("DR_ATTN=sage but sageattention could not be imported")
    else:
        raise ValueError(f"unknown DR_ATTN={attn}")

    # 3. sinusoidal_embedding_1d 原来在 torch.cuda.current_device() 上分配，改成跟随输入的设备，数值不变
    def sinusoidal_embedding_1d(dim, position):
        half = dim // 2
        position = position.type(torch.float64)
        sinusoid = torch.outer(position, torch.pow(
            10000, -torch.arange(half, device=position.device, dtype=torch.float64).div(half)))
        return torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    M.sinusoidal_embedding_1d = sinusoidal_embedding_1d
    import wan.modules.causal_model as CM
    CM.sinusoidal_embedding_1d = sinusoidal_embedding_1d

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    _DONE = True
    print(f"[dr.env] krea code: {KREA_DIR}  attention backend: {attn}")
