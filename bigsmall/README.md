# BIGSMALL reproduction

A reproduction of *Plan Big, Paint Small* (Luo & Li, [arXiv 2611.28402](https://arxiv.org/abs/2611.28402)).
It is independent of `dr/`: it only reuses `dr/env.py` and `dr/loaders.py` to load the models. The paper
names no code release, so this was written from the paper text alone. The paper text (no appendix) leaves
some choices open; each one is listed under [Not stated in the paper](#not-stated-in-the-paper).

## What is implemented

| Paper | Code |
| --- | --- |
| Both models four-step, t = 1000, 937.5, 833.3, 625; Eq. 1 re-noising; t = 0 context pass after each chunk (Sec. 3) | `BigSmall.generate`. The 14B-only and 1.3B-only paths are bit-identical to the native Self-Forcing/Krea causal loop (CPU test) |
| Shared initial and re-noising noise across methods (Sec. 3, 5.1) | `Noise(seed, prompt)`: drawn on the CPU per (chunk, step), so it is the same for every method and machine |
| Budget F_c ∈ {0, 1, 4}, Eq. 2; plan chunk; sketch/skip (Sec. 4.1) | `Config`, `BigSmall.budget` |
| Renderer cache: exact, dense, all chunks (Sec. 4.2) | `CS` |
| Planner cache: approximate (top 25% moving tokens per frame by \|x^f − x^(f−1)\|, 3×3 dilation; other tokens copy K/V from the previous frame, keys re-rotated by Δf, values copied), windowed (sink + chunk c−1), lazy (encoded only when the next chunk calls the 14B; dense if c−2 was never encoded) (Sec. 4.2, Fig. 3) | `BigSmall._encode_b`, `_prep_b`. The re-encode is a real **sparse forward**: only the moving tokens go through the network (`fwd.Net.forward(idx=…, fill=…)`) |
| Eq. 3 change score; τ for a 70% skip target on held-out prompts; chunk 1 always sketched; run cap 2; two forced sketches after a prompt switch (Sec. 4.3) | `change_score`, `budget`, `scripts/bs_calibrate.py` |
| Late exit: renderer tokens whose prediction changes < θ between steps 2 and 3 skip step 4 and keep their cache slots (Sec. 4.3) | Sparse step-4 forward over the remaining tokens; exited tokens keep their step-3 x0 and step-3 K/V |
| Long videos: renderer keeps a sink chunk + the 6 most recent chunks, keys re-rotated when the window shifts (Sec. 4.3) | `pos`, `full_window`, `KVCache.arrange` |
| BIGSMALL-Fast: plan chunk only (Table 1 †) | `method="fast"` |
| Table 1: 14B / 1.3B, SRDiffusion-style (14B takes the first 1–2 steps of every chunk, exact dense cache) | `b14`, `s13`, `srd1`, `srd2` |
| Table 4 ablations: no plan chunk, plan with 2 of 4 steps, no run cap, skip targets 70/50/30, 14B step 1 on every chunk with each cache type | `plan0`, `plan2`, `nocap`, `bigsmall_q{70,50,30}`, `every_exact`, `every_win` |
| Metrics: VBench standard on 946 prompts (944 unique) × 5 seeds, official normalisation, Total = (4Q + S)/5, paired bootstrap 95% CI vs 14B; DiT time without VAE decoding, FPS = 81/T; end-to-end speed-up | `scripts/bs_report.py` |

## Running it

```bash
conda activate drgen
python scripts/bs_prompts.py --out runs/bigsmall
python scripts/s1_encode_prompts.py --prompts runs/bigsmall/vbench/prompts.json  --out runs/bigsmall/vbench/embeds
python scripts/s1_encode_prompts.py --prompts runs/bigsmall/heldout/prompts.json --out runs/bigsmall/heldout/embeds

# τ (70/50/30% skip) and late-exit θ on 32 held-out MovieGen prompts
python scripts/bs_calibrate.py --prompts runs/bigsmall/heldout/prompts.json --embeds runs/bigsmall/heldout/embeds \
    --out runs/bigsmall/calib.json --dev_s cuda:0 --dev_b cuda:0,cuda:1

# Table 1 rows (944 prompts × 5 seeds; use --seeds 0 for the seed-0 protocol of Table 4)
python scripts/bs_generate.py --methods b14 s13 bigsmall fast srd1 srd2 --seeds 0 1 2 3 4 \
    --prompts runs/bigsmall/vbench/prompts.json --embeds runs/bigsmall/vbench/embeds \
    --out runs/bigsmall/vbench --calib runs/bigsmall/calib.json --dev_s cuda:0 --dev_b cuda:0,cuda:1
# Table 4 rows
python scripts/bs_generate.py --methods plan0 plan2 nocap bigsmall_q50 bigsmall_q30 every_exact every_win --seeds 0 ...

conda activate dreval
python scripts/bs_report.py --root runs/bigsmall/vbench --full_info VBench_full_info.json --eval
```

Tests: `python tests/test_bigsmall_cpu.py` (CPU, tiny random models, about 3 minutes).

## Hardware

The paper uses one RTX PRO 6000 (96 GB). The 14B baseline with a full 21-frame cache needs about 60 GB
(the paper reports a 60.2 GB peak), which does not fit on a 48 GB A6000. `--dev_b cuda:0,cuda:1` splits the
14B's 40 blocks over two GPUs (blocks 0–19 and 20–39). This is plain layer placement and does not change
the numbers. Execution stays serial, as in the paper. Expect slower absolute times than the paper, and an
extra GPU-to-GPU hop per 14B forward, which is small. The 1.3B, its cache and the VAE sit on `--dev_s`.

## Not stated in the paper

| Item | Choice here |
| --- | --- |
| Sink of the planner window ("a sink frame" in Sec. 4.2 vs "the sink c_0" in Fig. 3) | The whole chunk 0 (`--planner_sink chunk`); `frame` is available |
| RoPE positions of the windowed planner cache | The positions the renderer uses for the same chunks (absolute while the video fits in 21 latent frames, then the rolled compact positions) |
| Eq. 3 details: residual norm, the meaning of "±2 positions", frame pairing | Mean \|Δ\| over the 64-d patch vector; a ±2 spatial window on the token grid; frame f of c−1 vs frame f of c−2 |
| Norm in \|x^f − x^(f−1)\| for moving tokens | Mean \|Δ\| per token |
| What the sparse re-encode attends to | The planner window (sink + chunk c−2 if it is encoded) plus the whole chunk, with static tokens' K/V already copied in |
| Static-token source within a chunk | Chained: frame f copies from frame f−1 (Fig. 3, "from the previous frame"); frame 0 copies from the last frame of chunk c−2 |
| Held-out prompts for calibration | 32 MovieGenVideoBench_extended prompts (no overlap with VBench) |
| Skip-rate denominator for the 70% target | Chunks decided by the score (c ≥ 2). Over all non-plan chunks, at most 67% can be skipped with the run cap |
| Late-exit threshold θ | `--le_share` quantile (default 0.5) of the per-token change between steps 2 and 3 on the held-out rollouts |
| Whether BIGSMALL-Fast uses late exit | Yes (same renderer); drop it by editing the `fast` preset |
| 14B with 3 or 2 steps (Table 1) | Schedule not stated; pass a custom one via `Config(b_steps=…)` |
| VAE / text encoder | Wan2.1 VAE (Krea's streaming decoder), UMT5-XXL; no CFG (both models are distilled) |

## Not reproduced

- **Other baselines**: SDVG, exact speculative decoding, Forcing-KV and Speculative Forcing. These are separate
  methods, and the paper does not give their settings.
- **LoCoT2V-Bench**: generation is supported (`--n_chunks`, rolling context, a full paragraph as the prompt).
  Scoring needs the official LoCoT2V toolkit and data, which are not included here.
- **Prompt-switch set** (172 videos, 21 chunks, a switch every 7 chunks): the mechanism is implemented
  (`Config.switch_every`, a list of conditions), but the paper does not say how those 172 prompt sequences
  were built.
