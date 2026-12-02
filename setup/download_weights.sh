#!/usr/bin/env bash
# ~45 GB total.  Run from dr_val/ inside the drgen env:   bash setup/download_weights.sh
#   Wan2.1-T2V-1.3B: only T5 encoder + VAE + tokenizer (~12 GB; the 1.3B base DiT is not needed)
#   Self-Forcing 1.3B DMD checkpoint (~5 GB, includes EMA weights)
#   Krea Realtime 14B (~28 GB, bf16 safetensors).  No Wan2.1-14B base download is needed:
#   the 14B architecture is read from the checkpoint itself.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_ENABLE_HF_TRANSFER=${HF_HUB_ENABLE_HF_TRANSFER:-0}

huggingface-cli download Wan-AI/Wan2.1-T2V-1.3B \
  --include "models_t5_umt5-xxl-enc-bf16.pth" "Wan2.1_VAE.pth" "google/*" "config.json" \
  --local-dir weights/Wan2.1-T2V-1.3B
huggingface-cli download gdhe17/Self-Forcing checkpoints/self_forcing_dmd.pt --local-dir weights/self_forcing
huggingface-cli download krea/krea-realtime-video krea-realtime-video-14b.safetensors --local-dir weights/krea

ls -lh weights/Wan2.1-T2V-1.3B weights/self_forcing/checkpoints weights/krea
# TAEW2.1 tiny decoder (time option C, ~22 MB)
mkdir -p weights/taehv && wget -nc -P weights/taehv https://github.com/madebyollin/taehv/raw/main/taew2_1.pth
