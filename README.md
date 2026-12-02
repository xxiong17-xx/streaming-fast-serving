# Draft/Refine Streaming Text-to-Video

Training-free streaming text-to-video with two off-the-shelf, few-step distilled, block-causal Wan2.1 models:
**Krea Realtime 14B** drafts each slice, and **Self-Forcing 1.3B** refines it on a second GPU.

> **TL;DR.** With the draft and the refine running in parallel on two GPUs, the best configuration
> (`d14_k2_h833_r625_fn833_re_ff13re`) is **statistically tied with 14B 4-step on VisionReward**
> (88 VBench prompts, paired test) and runs at **3.89 s per slice on 2×A6000**. That is **2.4× faster
> than 14B 4-step on one GPU** and about **1.2× faster than an *estimated* 2-GPU tensor-parallel 14B**.

## Contents

- [Setup](#setup)
- [Results](#results)
  - [1. Single model only](#1-single-model-only)
  - [2. 14B then 1.3B, fully serial](#2-14b-then-13b-fully-serial)
  - [3. 14B then 1.3B, parallel with a draft](#3-14b-then-13b-parallel-with-a-draft)
- [Reproducing](#reproducing)
- [Caveats](#caveats)

## Setup

| Item | Value |
| --- | --- |
| Models | Self-Forcing 1.3B (GPU0, with the VAE) and Krea Realtime 14B (GPU1) |
| Timesteps | 1000 → 937.5 → 833.3 → 625 (Krea natively adds a t = 0 "polish" step) |
| Resolution | 480×832 |
| Slice | 3 latent frames = 12 pixel frames; each video is 7 slices (about 5 s) |
| Hardware | 2× RTX A6000 (48 GB) with NVLink; times are seconds per slice |
| Standard eval set | 88 official VBench prompts (8 per dimension, extended prompts), 1 sample each |
| Pilot eval set | 3 hand-picked high-motion prompts (unreliable; see [Caveats](#caveats)) |

**Metrics**

- **VR**: VisionReward. **ΔVR** is the paired difference against 14B 4-step, with a bootstrap 95% CI.
- **Boundary error**: RAFT warp error across slice boundaries (lower is better).
- **Retention** = (VR − VR<sub>1.3B</sub>) / (VR<sub>14B</sub> − VR<sub>1.3B</sub>).
- **VBench Total**: official weights. It barely separates these configurations at this sample size.

## Results

### 1. Single model only

Standard set (88 prompts).

| Config | Steps | VR | ΔVR vs 14B 4-step [95% CI] | VBench Total | Boundary error | s / slice | Speed-up vs 14B 4-step |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1.3B only (`base13`) | 4 | 0.1309 | −0.0153 [−0.022, −0.009] | 82.94 | 124.5 | ~2.3 | ~4× |
| 14B only, 4 steps (`base14_nopol`) | 4 | 0.1462 | reference | 83.51 | 84.2 | 9.26 | 1.00× |
| 14B only, Krea native (`base14`) | 4 + polish | 0.1457 | −0.0005 [−0.004, +0.002] | 83.46 | 85.2 | 10.96 | 0.84× |

The polish step adds nothing (60 of 88 prompts tie exactly), so 14B 4-step is the reference.

### 2. 14B then 1.3B, fully serial

Each slice runs 14B, then 1.3B, then the next slice. The 14B's context is the *refined* previous slice,
so only one model works at a time. These were tested **on the pilot set only**.

| Config | How the slice is made | VR (pilot) | Retention (pilot) | Boundary / 14B (pilot) | s / slice (est.) | Speed-up vs 14B 4-step |
| --- | --- | --- | --- | --- | --- | --- |
| `rv_A_k1` | 14B step 1000, then 1.3B finishes 937.5 → 833 → 625 | 0.136 | 0.61 | 1.20 | ~4.7 | ~2.0× |
| `rv_A_k2` | 14B steps 1000 → 937.5, then 1.3B finishes 833 → 625 | 0.104 | 0.15 | 1.21 | ~6.1 | ~1.5× |
| `d14_k1_r625_A` | 14B drafts a clean slice in 1 step; 1.3B re-noises it to 625 and refines | 0.134 | 0.57 | 1.19 | ~4.1 | ~2.3× |

Pilot references: 1.3B only VR 0.094, Krea 14B VR 0.163.

- Serial times are estimated by adding up measured step times: cache writes, denoise steps, and decode plus re-encode.
- Each slice pays for both models in sequence, and on two GPUs one of them always sits idle. So a serial pipeline is no faster than running 14B with tensor parallelism (~4.63 s, estimated).
- None of these configurations reached full 14B quality, even on the pilot.

### 3. 14B then 1.3B, parallel with a draft

While the 14B drafts slice *t+1*, the 1.3B refines slice *t*. Each model has its own KV cache:

- the 14B's context is its **own previous draft**;
- the 1.3B's context is the **previous refined slice**;
- both contexts have their first frame re-encoded (`_re_ff13re`).

Timing uses two lossless system optimizations:

- **A**: on the critical path, decode only the latent that the re-encode needs.
- **F**: GPU0 writes the 14B cache layer by layer over NVLink while GPU1 denoises one layer behind.

Standard set (88 prompts). The best configuration with a 1-step 14B, and the best with a 2-step 14B:

| Config | 14B steps | 1.3B steps | VR | ΔVR vs 14B 4-step [95% CI] | VBench Total | Boundary error | s / slice | Speed-up vs 14B 4-step (1 GPU / 2-GPU TP est.) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Best 1-step 14B:** `d14_k1_r937_re_ff13re` | 1000 | 937.5 → 833 → 625 | 0.1407 | −0.0055 [−0.012, −0.000] (slightly worse) | 84.56 | 114.2 | ~3.56 (est.) | 2.6× / 1.3× |
| **Best 2-step 14B:** `d14_k2_h833_r625_fn833_re_ff13re` | 1000 → 833 | 625 (first latent of the slice at 833) | 0.1455 | −0.0008 [−0.005, +0.004] (**tie**) | 83.75 | 95.4 | 3.89 | 2.4× / 1.2× |

- **2-step 14B.** Tied with 14B 4-step on VR. Boundary error is about 5% higher, which is not significant (CI ×0.98–1.14).
- **The `fn833` trick.** The slice's first latent gets extra noise inside the same single 1.3B forward pass. This lowers boundary error by about 3%.
- **Alternative.** `d14_k2_h937_r833_re_ff13re` (14B 1000 → 937.5, 1.3B 833 → 625) has the highest VR (0.1478, also a tie) but worse boundary error (105.2).
- **1-step 14B.** Slightly worse VR, and it jitters more: its within-slice error is close to 1.3B's. It is only about 9% faster than the 2-step configuration.
- **Key finding.** When the 14B jumps straight from 1000 to 625, quality falls to 1.3B level, whatever the 1.3B does. Keeping consecutive timesteps close (1000 → 833 → 625) is what lets the parallel setup match 14B.

## Reproducing

```bash
# generation env
conda activate drgen
python scripts/s0_vbench_prompts.py --k 8 --full_info runs/vbench/VBench_full_info.json
python scripts/s1_encode_prompts.py --prompts runs/vbench/prompts.json --out runs/vbench/embeds
python scripts/s2_grid.py --layout split --no_latents \
    --prompts runs/vbench/prompts.json --embeds runs/vbench/embeds --out runs/vbench \
    --variants base13 base14 base14_nopol d14_k1_r937_re_ff13re d14_k2_h833_r625_fn833_re_ff13re

# component timing (A / F); run on an idle machine
python scripts/s3_opt_bench.py --dev0 cuda:0 --dev1 cuda:1 --out runs/step3/opt.json

# evaluation: VBench + optical flow (dreval env), VisionReward (vr env), then the report
./run_eval.sh
```

## Caveats

- **Pilot vs standard.** The 3-prompt pilot badly overstated quality: one configuration had retention 0.90 on the pilot and 0.06 on the standard set. Only use the standard-set results.
- **Timing.** Our per-slice times are added up from measured component times. A real end-to-end two-GPU pipeline has not been built yet.
- **Baseline.** The 2-GPU tensor-parallel 14B time (4.63 s) is an ideal halving, not a measurement.
- **Serial configurations** (Section 2) were only run on the pilot set.
- **Not yet tested:** long videos (≥ 30 s), a human preference study, and timing on H100.
