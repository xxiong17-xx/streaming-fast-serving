"""Explicit forward of a causal Wan generator (CausalWanModel from krea-ai/realtime-video, used by
both Self-Forcing 1.3B and Krea Realtime 14B) over one latent chunk, with three controls the
model's own `_forward_inference` does not expose:

  * where the chunk's K/V go in the cache (slot) and which RoPE frame positions it gets (pos),
    independently of each other, so a cache can hold a non-contiguous window (sink + chunk c-1);
  * a token subset `idx`: only those tokens are run through the network (queries, MLPs, head);
    the other tokens of the chunk take part in attention only through K/V already in their cache
    slots (written by `fill`, or left from an earlier forward). This is the sparse forward used by
    the approximate planner cache and by late exit;
  * blocks may live on several GPUs (layer split), the hidden state hops between them.

Every op mirrors CausalWanModel._forward_inference / CausalWanAttentionBlock / CausalWanSelfAttention
/ causal_rope_apply / CausalHead op for op (same dtypes, same order); with idx=None it reproduces
the model's own cached forward (checked in tests/test_bigsmall_cpu.py).
"""
import torch

FS = 1560                 # tokens per latent frame (480x832 -> 60x104 latent -> 30x52 patches)
GH, GW = 30, 52           # token grid
LAT = (16, 60, 104)


def patchify(lat):
    """[..., 16, 60, 104] -> [..., 30, 52, 64] token vectors in the head's (q, r, c) order."""
    *b, c, h, w = lat.shape
    x = lat.reshape(*b, c, GH, 2, GW, 2)                    # c, h, q, w, r
    n = len(b)
    perm = list(range(n)) + [n + 1, n + 3, n + 2, n + 4, n]  # h, w, q, r, c
    return x.permute(*perm).reshape(*b, GH, GW, 64)


class Net:
    """Wraps a loaded CausalWanModel. `set_prompt` once per prompt (or prompt switch)."""

    def __init__(self, model, name="net"):
        import wan.modules.causal_model as CM
        from wan.modules.attention import attention
        self.CM = CM
        self.attention = attention
        self.m = model
        self.name = name
        a = model.arch
        self.L = a["num_layers"]
        self.H = a["num_heads"]
        self.D = a["dim"] // a["num_heads"]
        self.dev0 = model.patch_embedding.weight.device
        self.dtype = model.patch_embedding.weight.dtype
        self.block_dev = [next(b.parameters()).device for b in model.blocks]
        c = self.D // 2
        self.tdim = c - 2 * (c // 3)
        ft, fh, fw = model.freqs.split([self.tdim, c // 3, c // 3], dim=1)
        devs = sorted(set(self.block_dev), key=str)
        self.freqs = {d: (ft.to(d), fh.to(d), fw.to(d)) for d in devs}
        self.ctx = None
        self.xkv = None

    # ---------------------------------------------------------------- prompt
    @torch.no_grad()
    def set_prompt(self, cond):
        """cond: UMT5 embedding [1, 512, 4096] (zero-padded, as Wan's text encoder returns it)."""
        m = self.m
        cond = cond.to(self.dev0, self.dtype)
        ctx = m.text_embedding(torch.stack([torch.cat([u, u.new_zeros(m.text_len - u.size(0), u.size(1))])
                                            for u in cond]))
        self.ctx = {d: ctx.to(d) for d in set(self.block_dev)}
        self.xkv = [dict(k=None, v=None, is_init=False) for _ in range(self.L)]

    # ------------------------------------------------------------------ rope
    def rope(self, x, pos_tok, h, w):
        """x [1,s,n,d]; per-token temporal position, row, col.  = causal_rope_apply, per token."""
        ft, fh, fw = self.freqs[x.device]
        s, n = x.shape[1], x.shape[2]
        xc = torch.view_as_complex(x[0].to(torch.float64).reshape(s, n, -1, 2))
        f = torch.cat([ft[pos_tok], fh[h], fw[w]], dim=-1).reshape(s, 1, -1)
        return torch.view_as_real(xc * f).flatten(2)[None].type_as(x)

    def rerotate(self, k, delta):
        """Keys cached after RoPE at temporal position p -> the same keys at p + delta (values unchanged)."""
        if delta == 0:
            return k
        ft = self.freqs[k.device][0]
        rot = ft[abs(delta)]
        if delta < 0:
            rot = rot.conj()
        c = self.D // 2
        kc = torch.view_as_complex(k.to(torch.float64).reshape(*k.shape[:-1], c, 2).contiguous())
        kc[..., :self.tdim] = kc[..., :self.tdim] * rot
        return torch.view_as_real(kc).reshape(k.shape).to(k.dtype)

    # --------------------------------------------------------------- forward
    @torch.no_grad()
    def forward(self, cache, x, t, pos, idx=None, fill=None, head=True):
        """x: [1,F,16,60,104] chunk latent at timesteps t (scalar or per-frame list).
        The chunk's tokens go to cache slots [cache.n, cache.n+F) with RoPE frame positions
        pos..pos+F-1 and attend to cache slots [0, cache.n+F) (window + themselves).
        idx: active token indices into F*FS (None = all).  fill(layer, k, v): called per layer
        after the active tokens' K/V are written, before attention, to fill inactive tokens' K/V.
        Returns the flow prediction [1,F,16,60,104] (inactive tokens 0) or None if head=False."""
        assert self.ctx is not None, "set_prompt first"
        m, CM = self.m, self.CM
        F = x.shape[1]
        slot0 = cache.n
        assert slot0 + F <= cache.cap, f"{self.name}: cache full ({slot0}+{F}>{cache.cap})"
        dev = self.dev0
        if isinstance(t, (list, tuple)):
            ts = torch.tensor([list(map(float, t))], device=dev, dtype=torch.float32)
        else:
            ts = torch.full((1, F), float(t), device=dev, dtype=torch.float32)

        u = x[0].to(dev, self.dtype).permute(1, 0, 2, 3)                 # [16,F,60,104]
        tok = m.patch_embedding(u.unsqueeze(0)).flatten(2).transpose(1, 2)  # [1,F*FS,C]
        if idx is None:
            idx = torch.arange(F * FS, device=dev)
        else:
            idx = idx.to(dev)
            tok = tok[:, idx]
        fid = idx // FS
        hw = idx % FS
        hh, ww = hw // GW, hw % GW
        pos_tok = fid + int(pos)

        e = m.time_embedding(CM.sinusoidal_embedding_1d(m.freq_dim, ts.flatten()).type_as(tok))
        e0 = m.time_projection(e).unflatten(1, (6, m.dim)).unflatten(0, ts.shape)   # [1,F,6,C]

        xh = tok
        per_dev = {}
        for li, blk in enumerate(m.blocks):
            d = self.block_dev[li]
            if d not in per_dev:
                per_dev[d] = (e0.to(d), fid.to(d), hh.to(d), ww.to(d), pos_tok.to(d), idx.to(d))
            e0d, fidd, hd, wd, pd, idxd = per_dev[d]
            xh = xh.to(d)
            em = (blk.modulation.unsqueeze(1) + e0d).chunk(6, dim=2)                  # each [1,F,1,C]
            g = [z[:, fidd, 0] for z in em]                                           # per token [1,s,C]

            # ---- self-attention (CausalWanSelfAttention, kv_cache path)
            sa = blk.self_attn
            y = blk.norm1(xh) * (1 + g[1]) + g[0]
            s, n, dh = y.shape[1], self.H, self.D
            if sa.fused_projections:
                q, k, v = sa.to_qkv(y).chunk(3, dim=-1)
                q = sa.norm_q(q).view(1, s, n, dh)
                k = sa.norm_k(k).view(1, s, n, dh)
                v = v.view(1, s, n, dh)
            else:
                q = sa.norm_q(sa.q(y)).view(1, s, n, dh)
                k = sa.norm_k(sa.k(y)).view(1, s, n, dh)
                v = sa.v(y).view(1, s, n, dh)
            rq = self.rope(q, pd, hd, wd).type_as(v)
            rk = self.rope(k, pd, hd, wd).type_as(v)
            kb, vb = cache.k[li], cache.v[li]
            dst = slot0 * FS + idxd
            kb[:, dst] = rk
            vb[:, dst] = v
            if fill is not None:
                fill(li, kb, vb)
            end = (slot0 + F) * FS
            att = self.attention(rq, kb[:, :end], vb[:, :end])
            ya = sa.o(att.flatten(2))
            xh = xh + ya * g[2]

            # ---- cross-attention + ffn
            xh = xh + blk.cross_attn(blk.norm3(xh), self.ctx[d], None, crossattn_cache=self.xkv[li])
            yf = blk.ffn(blk.norm2(xh) * (1 + g[4]) + g[3])
            xh = xh + yf * g[5]

        if not head:
            return None
        xh = xh.to(dev)
        eh = e.unflatten(dim=0, sizes=ts.shape).unsqueeze(2)                       # [1,F,1,C]
        hm = (m.head.modulation.unsqueeze(1) + eh).chunk(2, dim=2)
        out = m.head.head(m.head.norm(xh) * (1 + hm[1][:, fid, 0]) + hm[0][:, fid, 0])   # [1,s,64]
        grid = out.new_zeros(F * FS, 64)
        grid[idx] = out[0]
        grid = grid.view(F, GH, GW, 2, 2, 16).permute(0, 5, 1, 3, 2, 4).reshape(F, *LAT)
        return grid[None]                                                          # [1,F,16,60,104]


class KVCache:
    """Per-layer K/V buffers (on each block's device) for `cap` frames.  Slots [0, n) are the
    attended window; `frames[i]` describes slot i as (chunk id, frame-in-chunk, RoPE position).
    Keys are stored after RoPE, so moving a frame to another position re-rotates its keys."""

    def __init__(self, net, cap):
        self.net = net
        self.cap = cap
        shape = (1, cap * FS, net.H, net.D)
        self.k = [torch.zeros(shape, dtype=net.dtype, device=d) for d in net.block_dev]
        self.v = [torch.zeros(shape, dtype=net.dtype, device=d) for d in net.block_dev]
        self.reset()

    def reset(self):
        self.n = 0
        self.frames = []

    def nbytes(self):
        return sum(x.numel() * x.element_size() for x in self.k + self.v)

    def commit(self, chunk, F, pos):
        """The forward that just ran wrote chunk `chunk` (F frames, positions pos..) at [n, n+F): keep it."""
        self.frames += [(chunk, f, pos + f) for f in range(F)]
        self.n += F

    def slot_of(self, chunk, f):
        for i, (c, ff, _) in enumerate(self.frames):
            if c == chunk and ff == f:
                return i
        return None

    def chunks(self):
        return sorted({c for c, _, _ in self.frames})

    def arrange(self, keep):
        """keep: list of (chunk, frame, new_pos) in window order.  Moves them to slots [0, len)
        (re-rotating keys whose position changes); everything else leaves the window."""
        src = [self.slot_of(c, f) for c, f, _ in keep]
        assert None not in src, f"arrange: missing frames {[k for k, s in zip(keep, src) if s is None]}"
        old_pos = [self.frames[s][2] for s in src]
        same = src == list(range(len(src))) and old_pos == [p for _, _, p in keep]
        if not same:
            for li in range(len(self.k)):
                for buf, is_k in ((self.k[li], True), (self.v[li], False)):
                    parts = []
                    for s, op, (_, _, np_) in zip(src, old_pos, keep):
                        seg = buf[:, s * FS:(s + 1) * FS]
                        parts.append(self.net.rerotate(seg, np_ - op) if is_k else seg)
                    new = torch.cat(parts, 1) if parts else None
                    if new is not None:
                        buf[:, :len(keep) * FS] = new
        self.frames = list(keep)
        self.n = len(keep)
