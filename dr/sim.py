"""Sequential (offline) simulation of the draft/refine pipeline and its baselines.

The generated video only depends on which latents each step uses as context, not
on wall-clock timing, so running the steps one after another reproduces exactly
what the two-GPU pipeline would output (doc section 2, step 2).

Notation (doc): D_i = draft of slice i (1.3B), R_i = refined slice i (14B).
One slice = 3 latent frames.  Steady state of the pipeline at time t:
    GPU0: D_t     <- context per mode below
    GPU1: R_{t-1} <- noise(D_{t-1}, t*), context R_{t-2}
Draft context modes:
    A  : R_{i-1}                 (wait for refine; serial upper bound)
    B  : R_{i-2} + D_{i-1}       (original plan, parallel)
    C  : D_{i-1}                 (never wait; simplest)
    A2 : R_{i-2} + R_{i-1}       (same length as B, all refined)  [optional]
    C2 : D_{i-2} + D_{i-1}       (same length as B, all drafts)   [optional]

Reverse split ("rv"): the 14B does the first k high-noise steps (composition and
motion), the 1.3B finishes the remaining low-noise steps (detail).  D_i is then the
14B's x0 prediction after k steps (S_i), R_i the 1.3B's final output.
Pipeline at time t:  GPU1: S_t <- 14B, ctx per mode;  GPU0: R_{t-1} <- 1.3B(noise(S_{t-1}), ctx R_{t-2})
14B context modes:   A: R_{i-1} (serial)   B: R_{i-2} + S_{i-1}   C: S_{i-1}

14B-draft / 1.3B-refine ("d14"): the 14B makes a complete draft S_i in k steps
(k=1: [1000]; k=2: [1000, 625]); the 1.3B re-noises S_i to a LOW t* and refines it
in 1-2 steps (or not at all, t_star=0).  Each model keeps its own KV cache:
  14B : own drafts S_{i-1}   (ctx C, fully parallel)  or  R_{i-1} (ctx A, serial reference)
  1.3B: own refined R_{i-1}
cache_t > 0 writes the 14B context re-noised to cache_t (Vidu-S2-style high-noise
history; Krea was not trained for this) instead of as a clean frame.
"""
import json
import time
from dataclasses import dataclass, asdict, replace

import torch

from .engine import randn_like_key

T_STAR_INDEX = {1000: 0, 937: 1, 833: 2, 625: 3}
LAT_SHAPE = (16, 60, 104)  # 480x832


@dataclass(frozen=True)
class Variant:
    name: str
    kind: str                 # dr | base13 | base14 | base13_native | refine13
    ctx: str = "B"            # draft context mode (dr)
    t_star: int = 625         # refine start timestep (dr / refine13)
    anchor: bool = False      # first slice fully by 14B, kept in both caches
    cache: str = "keep"       # refine-side cache write: keep (1 fwd) | skip (reuse last-step K/V)
    ff14: str = "reencode"    # first context frame on the 14B side: reencode (Krea) | raw
    ff13: str = "raw"         # first context frame on the 1.3B side
    polish: bool = True       # 14B adds Krea's final t=0 step (num_denoising_steps=5 default)
    k14: int = 0              # rv / d14: number of steps done by the 14B (1 or 2)
    cache_t: int = 0          # d14: timestep at which the 14B writes its context K/V (0 = clean, as trained)
    dec_draft: bool = False   # d14: also VAE-decode the draft stream so the 14B's own context gets Krea's
                              #      first-frame re-encode (otherwise that context frame is used raw)
    share_noise: bool = False # d14: every slice's 1.3B refine re-noises with the same noise tensor
    fn13: int = 0             # d14 (_fn<t>): in the 1.3B's first refine step the slice's first latent is noised
                              #      to t (> t*), the other two stay at t* -- one forward, per-frame timesteps
    h14: int = 0              # d14 (_h<t>): timestep of the 14B's 2nd step (default 625), e.g. _h833 = 1000, 833
    t13_extra: tuple = ()     # d14 (_s<t>): extra 1.3B refine steps appended after the t* schedule,
                              #      e.g. _r625_s300 = 1.3B steps at 625 then 300
    tae: bool = False         # d14 (_tae, time option C): draft stream decoded with TAEW2.1 (only feeds the
                              #      14B first-frame re-encode; the output stream R keeps the Wan VAE)
    kv_reuse: bool = False    # d14 (_kvr, time option B): context frames 1-2 reuse the K/V the 14B left in its
                              #      last denoise step (t=625 input, RoPE-shifted); only frame 0 is recomputed
    exact_test: bool = False  # refine13 only: reuse init noise/step noise -> must equal base13 at t*=1000

    def to_json(self):
        return asdict(self)


def full_schedule(sched):
    zt = torch.cat((sched.timesteps.cpu().float(), torch.tensor([0.0])))
    return [float(zt[1000 - s]) for s in (1000, 750, 500, 250)]  # ~[1000, 937.5, 833.3, 625]


class PixelStream:
    """Streaming VAE decode of one latent stream; keeps decoded frames on CPU."""

    def __init__(self, vae):
        self.vae = vae
        self.cache = vae.new_decode_cache()
        self.chunks = []
        self.n_slices = 0
        self.t_decode = 0.0

    def push(self, lat):
        t0 = time.time()
        px, self.cache = self.vae.decode(lat, self.cache)
        self.chunks.append(px[0].to("cpu", torch.float16))
        self.n_slices += 1
        self.t_decode += time.time() - t0

    def pixel(self, idx):
        for c in self.chunks:
            if idx < c.shape[0]:
                return c[idx]
            idx -= c.shape[0]
        raise IndexError(idx)

    def video(self):
        return torch.cat(self.chunks, 0)  # [T,3,H,W] in [-1,1]


class Runner:
    def __init__(self, eng13, eng14, vae, seed=0, tae=None):
        self.e13, self.e14, self.vae = eng13, eng14, vae
        self.tae = tae
        self.seed = seed
        sched = (eng13 or eng14).sched
        self.full = full_schedule(sched)

    # ------------------------------------------------------------ helpers
    def _noise(self, dev, *key):
        return randn_like_key((1, 3) + LAT_SHAPE, dev, torch.bfloat16, self.seed, *key)

    def _ctx(self, refs, ff, anchor, store, streams, dev):
        """refs: [(stream, slice)] in temporal order (anchor excluded)."""
        lats = [store[s][i].to(dev) for s, i in refs]
        if ff == "reencode" and not anchor and refs and refs[0][1] != 0 \
                and streams[refs[0][0]].n_slices > refs[0][1]:  # only streams that are decoded (not S/D in rv)
            s, i = refs[0]
            px = streams[s].pixel(12 * i)  # last pixel frame of latent 3i (Krea frame_context_cache[0])
            f0 = self.vae.encode_image(px).to(dev, lats[0].dtype)
            lats[0] = torch.cat([f0, lats[0][:, 1:]], 1)
            self.n_reencode += 1
        return lats

    def _gen(self, eng, x_init, schedule, ctx_lats, base_pos, step_key):
        pos = base_pos
        for c in ctx_lats:
            eng.prefill(c, pos)
            pos += c.shape[1]
        return eng.denoise(x_init, schedule, pos, step_key), pos

    def _draft_refs(self, mode, i):
        if mode == "A":
            return [("R", i - 1)]
        if mode == "C":
            return [("D", i - 1)]
        if mode == "B":
            return [("R", i - 2), ("D", i - 1)] if i >= 2 else [("D", 0)]
        if mode == "A2":
            return [("R", i - 2), ("R", i - 1)] if i >= 2 else [("R", 0)]
        if mode == "C2":
            return [("D", i - 2), ("D", i - 1)] if i >= 2 else [("D", 0)]
        raise ValueError(mode)

    @staticmethod
    def _drop_anchor(refs, anchor):
        return [r for r in refs if r[1] != 0] if anchor else refs

    # ---------------------------------------------------------------- run
    @torch.no_grad()
    def run(self, v: Variant, cond, n_slices, prompt_id=0, decode=True):
        e13, e14 = self.e13, self.e14
        d13 = e13.device if e13 is not None else None
        d14 = e14.device if e14 is not None else None
        if e13 is not None:
            e13.set_prompt(cond)
            e13.count.clear()
        if e14 is not None:
            e14.set_prompt(cond)
            e14.count.clear()
        self.n_reencode = 0
        P = prompt_id
        store = {"D": {}, "R": {}}
        if getattr(v, "tae", False) and self.tae is None:
            raise RuntimeError(f"{v.name} needs the TAE decoder (Runner(..., tae=TAEDecoder(dev)))")
        streams = {"D": PixelStream(self.tae if getattr(v, "tae", False) else self.vae), "R": PixelStream(self.vae)}
        need_D_px = v.ff13 == "reencode" and not v.anchor and v.kind == "dr"
        stats, t0 = [], time.time()
        sched14 = None
        anchor_frames = 0
        last_new14 = None  # position of the newest 14B block (for skip)

        def push(stream, i, lat):
            store[stream][i] = lat
            if decode and (stream == "R" or need_D_px):
                streams[stream].push(lat)

        def step14(i, x_init, schedule, refs):
            nonlocal last_new14
            refs = self._drop_anchor(refs, v.anchor)
            if v.cache == "skip" and refs:
                assert refs == [("R", i - 1)], "skip mode only for context = previous refined slice"
                assert v.anchor or v.ff14 == "raw", "skip mode needs anchor or raw first frame"
                e14.move_block(last_new14, anchor_frames, 3)
                pos = anchor_frames + 3
                x0 = e14.denoise(x_init, schedule, pos, ("step14", P, i))
            else:
                lats = self._ctx(refs, v.ff14, v.anchor, store, streams, d14)
                e14.truncate(anchor_frames)
                x0, pos = self._gen(e14, x_init, schedule, lats, anchor_frames, ("step14", P, i))
            last_new14 = pos
            return x0

        def step13(i, x_init, schedule, refs, step_key=None):
            refs = self._drop_anchor(refs, v.anchor)
            lats = self._ctx(refs, v.ff13, v.anchor, store, streams, d13)
            e13.truncate(anchor_frames)
            x0, _ = self._gen(e13, x_init, schedule, lats, anchor_frames, step_key or ("step13", P, i))
            return x0

        full14 = self.full + ([0.0] if v.polish else [])

        # ---------------------------------------------------------- baselines
        if v.kind == "base14":
            for i in range(n_slices):
                if i == 0 and v.anchor:
                    R0 = step14(0, self._noise(d14, "init", P, 0), full14, [])
                    push("R", 0, R0)
                    e14.truncate(0); e14.prefill(R0, 0); anchor_frames = 3
                    continue
                refs = [("R", i - 1)] if i >= 1 else []
                push("R", i, step14(i, self._noise(d14, "init", P, i), full14, refs))
        elif v.kind == "base13":
            # 1.3B alone, sliding-window context = previous slice (= the draft chain of mode C)
            for i in range(n_slices):
                refs = [("D", i - 1)] if i >= 1 else []
                lat = step13(i, self._noise(d13, "init", P, i), self.full, refs)
                store["D"][i] = lat
                store["R"][i] = lat
                if decode:
                    streams["D"].push(lat)
            streams["R"] = streams["D"]
        elif v.kind == "base13_native":
            assert n_slices * 3 <= e13.max_frames
            e13.truncate(0)
            for i in range(n_slices):
                x0 = e13.denoise(self._noise(d13, "init", P, i), self.full, 3 * i, ("step13", P, i))
                e13.prefill(x0, 3 * i)  # Self-Forcing context rerun at t=0
                push("R", i, x0)
        elif v.kind == "refine13":
            # step-1 sanity: 1.3B drafts (context C) and the same 1.3B refines them
            for i in range(n_slices):
                refs = [("D", i - 1)] if i >= 1 else []
                store["D"][i] = step13(i, self._noise(d13, "init", P, i), self.full, refs)
            sch = self.full[T_STAR_INDEX[v.t_star]:]
            for i in range(n_slices):
                D = store["D"][i]
                key = ("init", P, i) if v.exact_test else ("renoise", P, i)
                eps = self._noise(d13, *key)
                x = e13.add_noise(D, eps, sch[0])
                refs = [("R", i - 1)] if i >= 1 else []
                step_key = ("step13", P, i) if v.exact_test else ("step13r", P, i)
                R = step13(i, x, sch, refs, step_key=step_key)
                push("R", i, R)
                stats.append(self._diff(D, R, i))
        # ------------------------------------------------------- draft/refine
        elif v.kind == "dr":
            sch = self.full[T_STAR_INDEX[v.t_star]:] + ([0.0] if v.polish else [])
            for i in range(n_slices):
                if i == 0:
                    if v.anchor:
                        R0 = step14(0, self._noise(d14, "init", P, 0), full14, [])
                        store["D"][0] = R0.to(d13)
                        push("R", 0, R0)
                        e14.truncate(0); e14.prefill(R0, 0)
                        e13.truncate(0); e13.prefill(R0.to(d13), 0)
                        anchor_frames = 3
                        last_new14 = 0
                        continue
                    D = step13(0, self._noise(d13, "init", P, 0), self.full, [])
                else:
                    D = step13(i, self._noise(d13, "init", P, i), self.full, self._draft_refs(v.ctx, i))
                store["D"][i] = D
                if need_D_px and decode:
                    streams["D"].push(D)
                eps = self._noise(d14, "renoise", P, i)
                x = e14.add_noise(D.to(d14), eps, sch[0])
                R = step14(i, x, sch, [("R", i - 1)] if i >= 1 else [])
                store["R"][i] = R
                if decode:
                    streams["R"].push(R)
                stats.append(self._diff(D, R, i))
        # ------------------------------------------------- reverse split
        elif v.kind == "rv":
            k = v.k14
            assert k in (1, 2, 3), k
            hi, lo = self.full[:k], self.full[k:]
            for i in range(n_slices):
                if i == 0:
                    refs14 = []
                elif v.ctx == "A":
                    refs14 = [("R", i - 1)]
                elif v.ctx == "C":
                    refs14 = [("D", i - 1)]
                elif v.ctx == "B":
                    refs14 = [("R", i - 2), ("D", i - 1)] if i >= 2 else [("D", 0)]
                else:
                    raise ValueError(v.ctx)
                S = step14(i, self._noise(d14, "init", P, i), hi, refs14)
                store["D"][i] = S
                x = e13.add_noise(S.to(d13), self._noise(d13, "renoise", P, i), lo[0])
                R = step13(i, x, lo, [("R", i - 1)] if i >= 1 else [], step_key=("step13r", P, i))
                store["R"][i] = R
                if decode:
                    streams["R"].push(R)
                stats.append(self._diff(S, R, i))
        # ------------------------------------- 14B draft, 1.3B refine
        elif v.kind == "d14":
            sch14 = [self.full[0]] if v.k14 == 1 else [self.full[0], self.full[T_STAR_INDEX[v.h14 or 625]]]
            # t* on the trained 4-step grid -> remaining grid steps; any other t* (e.g. 400, 250) -> one step from t*
            sch13 = (self.full[T_STAR_INDEX[v.t_star]:] if v.t_star in T_STAR_INDEX else [float(v.t_star)]) \
                if v.t_star else None
            if sch13 and v.t13_extra:
                sch13 = list(sch13) + [float(t) for t in v.t13_extra]
            tc = self.full[T_STAR_INDEX[v.cache_t]] if v.cache_t else 0.0
            for i in range(n_slices):
                refs = [] if i == 0 else ([("R", i - 1)] if v.ctx == "A" else [("D", i - 1)])
                lats = self._ctx(refs, v.ff14, False, store, streams, d14)
                if v.kv_reuse and i >= 1:
                    # frames 1-2 of S_{i-1}: K/V from its last denoise forward at [p, p+3) -> [1, 3)
                    e14.move_block(pos_prev + 1, 1, 2)
                    e14.forward(lats[0][:, :1], 0.0, 0, kind="prefill1")  # (re-encoded) frame 0, clean
                    e14.truncate(3)
                    lats = []
                    pos = 3
                else:
                    e14.truncate(0)
                    pos = 0
                for c in lats:
                    if tc:
                        xc = e14.add_noise(c, self._noise(d14, "cache", P, i)[:, :c.shape[1]], tc)
                        e14.forward(xc, tc, pos, kind="prefill")
                    else:
                        e14.prefill(c, pos)
                    pos += c.shape[1]
                S = e14.denoise(self._noise(d14, "init", P, i), sch14, pos, ("step14", P, i))
                pos_prev = pos
                store["D"][i] = S
                if v.dec_draft:
                    streams["D"].push(S)
                if sch13:
                    eps = self._noise(d13, "renoise", P, 0 if v.share_noise else i)
                    sch = list(sch13)
                    if v.fn13 and i >= 1:
                        # first latent of the slice (next to the boundary) gets more noise, same single forward
                        t_hi = self.full[T_STAR_INDEX[v.fn13]] if v.fn13 in T_STAR_INDEX else float(v.fn13)
                        sch[0] = [t_hi] + [sch13[0]] * (S.shape[1] - 1)
                    x = e13.add_noise(S.to(d13), eps, sch[0])
                    R = step13(i, x, sch, [("R", i - 1)] if i >= 1 else [], step_key=("step13r", P, i))
                else:
                    R = S
                store["R"][i] = R
                if decode:
                    streams["R"].push(R)
                stats.append(self._diff(S, R, i))
        else:
            raise ValueError(v.kind)

        out = dict(
            variant=v.to_json(),
            R=torch.cat([store["R"][i].cpu() for i in range(n_slices)], 1),
            D=torch.cat([store["D"][i].cpu() for i in range(n_slices)], 1) if store["D"] else None,
            video=streams["R"].video() if decode else None,
            slice_stats=stats,
            forwards={"e13": dict(e13.count) if e13 else {}, "e14": dict(e14.count) if e14 else {}},
            n_reencode=self.n_reencode,
            wall_s=time.time() - t0,
        )
        return out

    @staticmethod
    def _diff(D, R, i):
        D = D.float().cpu(); R = R.float().cpu()
        d = R - D
        return dict(slice=i, rel_l2=float(d.norm() / D.norm().clamp_min(1e-8)),
                    mean_abs=float(d.abs().mean()),
                    cos=float(torch.nn.functional.cosine_similarity(D.flatten(), R.flatten(), dim=0)))
