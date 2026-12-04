"""BIGSMALL (Luo & Li, "Plan Big, Paint Small: Semantic-Aware Computation Allocation for Efficient
Autoregressive Video Generation", arXiv 2611.28402), training-free, Krea-Realtime-14B planner B +
Self-Forcing-1.3B renderer S, both four-step block-causal Wan2.1 models.

Paper -> code (section numbers are the paper's):
  Sec. 3   both models: chunks of 3 latent frames, schedule t = 1000, 937.5, 833.3, 625; after each step
           the x0 prediction is re-noised, x^(k+1) = (1 - s_{k+1}) x0^(k) + s_{k+1} eps (Eq. 1); a context
           pass at t = 0 writes each finished chunk into the model's KV cache.  Initial and re-noising
           noise are fixed per (seed, prompt, chunk, step) and shared by all methods (Sec. 3, 5.1).
  Sec. 4.1 per-chunk planner budget F_c in {0, 1, 4}: steps k <= F_c by B from C_B, the rest by S from
           C_S (Eq. 2).  Chunk 0 is a plan chunk (F_0 = 4); sketch chunks F_c = 1; skip chunks F_c = 0.
  Sec. 4.2 C_S exact and dense (context pass after every chunk).  C_B: approximate (only the top 25% of
           tokens per latent frame by |x^f - x^(f-1)|, 3x3-dilated, are re-encoded; every other token
           inherits K/V from the newest frame already in C_B at the same position, keys re-rotated by
           the temporal RoPE offset, values copied), windowed (B attends only to the sink and chunk c-1),
           lazy (chunk c-1 is encoded only when chunk c calls B; densely if chunk c-2 was not encoded).
  Sec. 4.3 change score s_c = mean(MaxPool3x3(r)), r = per-token residual of x_(c-1) to its nearest
           counterpart within +-2 positions in x_(c-2) (Eq. 3); sketch iff s_c >= tau (tau calibrated
           on held-out prompts for a 70% skip target); chunk 1 always sketched; at most two skips in a
           row; the first two chunks after a prompt switch sketched.  Late exit: renderer tokens whose
           prediction changes by less than a calibrated threshold between steps 2 and 3 skip step 4
           and keep their cache slots.  Long videos: C_S keeps a sink chunk + the six most recent
           chunks, keys re-rotated by the frame offset when the window shifts.
  BIGSMALL-Fast: plan chunk only (14B on chunk 0, 1.3B on all others).

Where the paper text leaves a choice open, the choice made here is marked NOT STATED in the code and
listed in bigsmall/README.md.
"""
import hashlib
import time
from dataclasses import dataclass, asdict, field

import torch
import torch.nn.functional as Fn

from .fwd import FS, LAT, KVCache, patchify

CH = 3  # latent frames per chunk


def stable_seed(*key):
    return int(hashlib.sha256(repr(key).encode()).hexdigest()[:15], 16)


class Noise:
    """Initial noise per chunk and re-noising noise per (chunk, step), drawn on the CPU from
    (seed, prompt) so every method and every machine sees the same tensors."""

    def __init__(self, seed, prompt_key, n_chunks, dtype=torch.bfloat16):
        g = torch.Generator().manual_seed(stable_seed("bigsmall", seed, prompt_key))
        self.init = [torch.randn((1, CH) + LAT, generator=g).to(dtype) for _ in range(n_chunks)]
        self.ren = [[torch.randn((1, CH) + LAT, generator=g).to(dtype) for _ in range(3)] for _ in range(n_chunks)]


@dataclass
class Config:
    method: str = "bigsmall"      # bigsmall | fast | b (14B only) | s (1.3B only)
    plan_steps: int = 4           # F_0 (Table 4 ablation: 0 or 2)
    sketch_steps: int = 1         # F_c of a sketch chunk (SRDiffusion-style baseline: 1 or 2)
    tau: float = None             # sketch iff s_c >= tau; None = every chunk >= 1 is sketched
    run_cap: int = 2              # max consecutive skips (None = no cap, Table 4 ablation)
    planner_cache: str = "approx"  # approx (+lazy) | exact (dense context pass of every chunk)
    planner_window: bool = True   # B attends to sink + chunk c-1 only
    planner_sink: str = "chunk"   # NOT STATED: Sec. 4.2 says "a sink frame", Fig. 3 "the sink c_0"
    top: float = 0.25
    dilate: int = 3
    le_theta: float = None        # late exit threshold (None = off); calibrated, value NOT STATED
    recent: int = 6               # rolling context: sink chunk + this many recent chunks
    switch_every: int = 0         # prompt switch every N chunks (0 = never)
    b_steps: tuple = None         # method b only: custom 14B timesteps (Table 1's 3/2-step rows, NOT STATED)

    def to_json(self):
        return asdict(self)


def change_score(a, b, rad=2):
    """Eq. 3: s_c = mean(MaxPool3x3(r)).  a = x_(c-1), b = x_(c-2) clean latents [1,3,16,60,104].
    NOT STATED and chosen here: tokens are the 2x2x16 patch vectors (64-d), the residual is their mean
    absolute difference, 'within +-2 positions' is a spatial +-2 window on the token grid, and frame f
    of chunk c-1 is matched against frame f of chunk c-2."""
    A = patchify(a[0].float().cpu())                                 # [3,30,52,64]
    B = patchify(b[0].float().cpu())
    big = torch.finfo(torch.float32).max
    Bp = Fn.pad(B.permute(0, 3, 1, 2), (rad, rad, rad, rad), value=float("nan")).permute(0, 2, 3, 1)
    H, W = A.shape[1], A.shape[2]
    r = torch.full(A.shape[:3], big)
    for dh in range(2 * rad + 1):
        for dw in range(2 * rad + 1):
            d = (A - Bp[:, dh:dh + H, dw:dw + W]).abs().mean(-1)
            r = torch.minimum(r, torch.nan_to_num(d, nan=big))
    return float(Fn.max_pool2d(r[:, None], 3, 1, 1).mean())


def token_change(a, b):
    """Per-token mean |a - b| over the 64-d patch vector, [F*FS] (a, b: [1,F,16,60,104])."""
    return patchify((a.float().cpu() - b.float().cpu())[0]).abs().mean(-1).flatten()


class BigSmall:
    def __init__(self, B, S, sched, dev_out=None):
        """B, S: fwd.Net for the 14B and the 1.3B (either may be None for the single-model baselines)."""
        self.B, self.S = B, S
        self.sched = sched
        zt = torch.cat((sched.timesteps.cpu().float(), torch.tensor([0.0])))
        self.full = [float(zt[1000 - s]) for s in (1000, 750, 500, 250)]  # 1000, 937.5, 833.3, 625
        self._ts = sched.timesteps.double().cpu()
        self._sig = sched.sigmas.double().cpu()
        self.dev_out = dev_out or (S or B).dev0
        self.CB = self.CS = None
        self.le_log = None  # set to [] to record the per-token step-2 -> 3 changes (late-exit calibration)

    # ------------------------------------------------------------- helpers
    def sigma(self, t):
        return float(self._sig[torch.argmin((self._ts - float(t)).abs())])

    def x0_of(self, x, flow, t):
        s = self.sigma(t)
        return (x.to(flow.device).double() - s * flow.double()).to(flow.dtype)

    def renoise(self, x0, eps, t):
        """Eq. 1, through the scheduler's own add_noise (same dtype path as the native loop)."""
        F = x0.shape[1]
        tt = torch.full((F,), float(t), device=x0.device)
        return self.sched.add_noise(x0.flatten(0, 1), eps.to(x0.device, x0.dtype).flatten(0, 1), tt) \
            .unflatten(0, x0.shape[:2])

    def _caches(self, n_chunks, cfg):
        cap_full = CH * (1 + min(cfg.recent, max(n_chunks - 1, 0))) + CH
        if self.S is not None and (self.CS is None or self.CS.cap < cap_full):
            self.CS = KVCache(self.S, cap_full)
        if self.B is not None:
            capb = cap_full if (cfg.method == "b" or cfg.planner_cache == "exact" or not cfg.planner_window) \
                else 3 * CH
            if self.CB is None or self.CB.cap < capb:
                self.CB = KVCache(self.B, capb)
        for c in (self.CS, self.CB):
            if c is not None:
                c.reset()

    def pos(self, t, ch, cfg):
        """RoPE start position of chunk `ch` while chunk `t` is generated: sink chunk 0 at 0, the recent
        chunks contiguous after it (= absolute positions while the video fits in the window)."""
        if ch == 0:
            return 0
        recent = list(range(max(1, t - cfg.recent), t))
        return CH + CH * (len(recent) if ch == t else recent.index(ch))

    def full_window(self, t, cfg):
        chunks = ([0] if t > 0 else []) + list(range(max(1, t - cfg.recent), t))
        return [(c, f, self.pos(t, c, cfg) + f) for c in chunks for f in range(CH)]

    def planner_window(self, t, cfg, prev):
        sink = [0, 1, 2] if cfg.planner_sink == "chunk" else [0]
        keep = [(0, f, f) for f in sink]
        if prev is not None:
            keep += [(prev, f, self.pos(t, prev, cfg) + f) for f in range(CH) if not (prev == 0 and f in sink)]
        return keep

    # --------------------------------------------------- planner cache C_B
    def _encode_b(self, j, cfg, st):
        """Lazy context pass of chunk j into C_B (Sec. 4.2)."""
        CB, B, x = self.CB, self.B, self.out[j]
        prev = j - 1
        have_prev = j > 0 and prev in CB.chunks()
        ctx = self.planner_window(j, cfg, prev if have_prev else None) if j > 0 else []
        CB.arrange(ctx)
        pj = self.pos(j, j, cfg)
        if cfg.planner_cache != "approx" or not have_prev:
            B.forward(CB, x, 0.0, pj, head=False)
            CB.commit(j, CH, pj)
            st["b_dense"] += 1
            return
        # sparse re-encode of the moving tokens (Sec. 4.2 "Approximate")
        dev = B.dev0
        k_top = max(1, int(round(cfg.top * FS)))
        refs = [self.out[prev][:, CH - 1]] + [x[:, f - 1] for f in range(1, CH)]
        moving, static = [], []
        for f in range(CH):
            d = token_change(x[:, f:f + 1], refs[f][:, None])                    # |x^f - x^(f-1)| per token
            top = torch.zeros(FS)
            top[d.topk(k_top).indices] = 1.0
            mv = Fn.max_pool2d(top.view(1, 1, 30, 52), cfg.dilate, 1, cfg.dilate // 2).flatten() > 0
            moving.append(torch.nonzero(mv).flatten() + f * FS)
            static.append(torch.nonzero(~mv).flatten())
        idx = torch.cat(moving)
        slot0 = CB.n
        src = [(CB.slot_of(prev, CH - 1), self.pos(j, prev, cfg) + CH - 1)] + \
              [(slot0 + f - 1, pj + f - 1) for f in range(1, CH)]
        static_dev = {}

        def fill(li, kb, vb):
            d = kb.device
            if d not in static_dev:
                static_dev[d] = [s.to(d) for s in static]
            for f in range(CH):
                s_slot, s_pos = src[f]
                st_ = static_dev[d][f]
                a, b = s_slot * FS + st_, (slot0 + f) * FS + st_
                kb[:, b] = B.rerotate(kb[:, a], (pj + f) - s_pos)
                vb[:, b] = vb[:, a]

        B.forward(CB, x, 0.0, pj, idx=idx.to(dev), fill=fill, head=False)
        CB.commit(j, CH, pj)
        st["b_sparse"] += 1
        st["b_tokens"].append(idx.numel() / (CH * FS))

    def _prep_b(self, c, cfg, st):
        CB = self.CB
        if cfg.method == "b" or cfg.planner_cache == "exact":
            # every finished chunk was already written densely (non-lazy)
            keep = self.full_window(c, cfg) if not cfg.planner_window or cfg.method == "b" else \
                self.planner_window(c, cfg, c - 1 if c > 0 else None)
            CB.arrange(keep if c > 0 else [])
            return
        if c == 0:
            CB.arrange([])
            return
        if (c - 1) not in CB.chunks():
            self._encode_b(c - 1, cfg, st)
        CB.arrange(self.planner_window(c, cfg, c - 1))

    # ----------------------------------------------------------- decisions
    def budget(self, c, cfg, st):
        """F_c, and the logged score."""
        score = change_score(self.out[c - 1], self.out[c - 2]) if c >= 2 else None
        st["score"] = score
        if cfg.method == "b":
            return len(cfg.b_steps or self.full)
        if cfg.method == "s":
            return 0
        if c == 0:
            return cfg.plan_steps
        if cfg.method == "fast":
            return 0
        k = c % cfg.switch_every if cfg.switch_every else c
        forced = c == 1 or (cfg.switch_every and c >= cfg.switch_every and k in (0, 1))
        if forced or cfg.tau is None:
            return cfg.sketch_steps
        if cfg.run_cap is not None and self.run >= cfg.run_cap:
            return cfg.sketch_steps
        return cfg.sketch_steps if score >= cfg.tau else 0

    # --------------------------------------------------------------- video
    @torch.no_grad()
    def generate(self, cfg, conds, noise, n_chunks=7):
        """conds: one UMT5 embedding, or a list (prompt switch every cfg.switch_every chunks).
        Returns latents [1, 3*n_chunks, 16, 60, 104] and per-chunk stats."""
        assert cfg.planner_cache == "exact" or cfg.planner_window, "the approximate planner cache is windowed"
        if not isinstance(conds, (list, tuple)):
            conds = [conds]
        self._caches(n_chunks, cfg)
        self.out, self.run = [], 0
        stats = []
        cur = None
        for c in range(n_chunks):
            pi = (c // cfg.switch_every) % len(conds) if cfg.switch_every else 0
            if pi != cur:
                for net in (self.B, self.S):
                    if net is not None:
                        net.set_prompt(conds[pi])
                cur = pi
            st = dict(chunk=c, b_dense=0, b_sparse=0, b_tokens=[], le_frac=0.0)
            F = self.budget(c, cfg, st)
            sched = list(cfg.b_steps) if (cfg.method == "b" and cfg.b_steps) else self.full
            st["F"] = F
            st["mode"] = cfg.method if cfg.method in ("b", "s") else \
                ("plan" if c == 0 and F == len(sched) else ("skip" if F == 0 else "sketch"))
            if c > 0 and cfg.method in ("bigsmall", "fast"):
                self.run = self.run + 1 if F == 0 else 0
            pc = self.pos(c, c, cfg)
            x = noise.init[c]
            x0s = []
            if F > 0:
                self._prep_b(c, cfg, st)
            if F < len(sched):
                self.CS.arrange(self.full_window(c, cfg))
            for k, t in enumerate(sched):
                if k < F:
                    net, cache = self.B, self.CB
                else:
                    net, cache = self.S, self.CS
                idx = None
                if net is self.S and k == len(sched) - 1 and k >= F + 2 and \
                        (cfg.le_theta is not None or self.le_log is not None):
                    ch = token_change(x0s[-1], x0s[-2])                        # steps 2 -> 3
                    if self.le_log is not None:
                        self.le_log.append(ch)
                if net is self.S and k == len(sched) - 1 and cfg.le_theta is not None and k >= F + 2:
                    keep = ch >= cfg.le_theta
                    st["le_frac"] = float(1 - keep.float().mean())
                    idx = torch.nonzero(keep).flatten()
                if idx is not None and idx.numel() == 0:                       # every token exited
                    x0s.append(x0s[-1])
                    continue
                flow = net.forward(cache, x, t, pc, idx=idx)
                x0 = self.x0_of(x, flow, t)
                if idx is not None:
                    m = torch.zeros(CH * FS, dtype=torch.bool)
                    m[idx] = True
                    m = m.view(CH, 30, 52)[:, :, None, :, None].expand(CH, 30, 2, 52, 2).reshape(CH, 60, 104)
                    m = m[None, :, None].to(x0.device)
                    x0 = torch.where(m, x0, x0s[-1].to(x0.device))             # exited tokens keep step-3 x0
                x0s.append(x0)
                if k < len(sched) - 1:
                    x = self.renoise(x0, noise.ren[c][k], sched[k + 1])
            out = x0s[-1].to(self.dev_out)
            self.out.append(out)
            # context passes at t=0 (Sec. 3): C_S after every chunk; C_B only for the 14B-only model and
            # the exact (non-lazy) planner cache -- the approximate one is lazy (Sec. 4.2)
            if self.S is not None and cfg.method != "b":
                self.S.forward(self.CS, out, 0.0, pc, head=False)
                self.CS.commit(c, CH, pc)
            if self.B is not None and (cfg.method == "b" or (cfg.planner_cache == "exact" and cfg.method != "s")):
                if F == 0:
                    self._prep_b(c, cfg, st)  # same window the chunk's denoising would have used
                self.B.forward(self.CB, out, 0.0, pc, head=False)
                self.CB.commit(c, CH, pc)
            st["b_tokens"] = (sum(st["b_tokens"]) / len(st["b_tokens"])) if st["b_tokens"] else None
            stats.append(st)
        return torch.cat(self.out, 1), stats


def timed(fn, devices):
    for d in devices:
        if d.type == "cuda":
            torch.cuda.synchronize(d)
    t0 = time.perf_counter()
    r = fn()
    for d in devices:
        if d.type == "cuda":
            torch.cuda.synchronize(d)
    return r, time.perf_counter() - t0
