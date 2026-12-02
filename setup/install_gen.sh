#!/usr/bin/env bash
# Generation env (no Docker needed).  Run from the dr_val/ folder:
#   bash setup/install_gen.sh
# Creates conda env "drgen" (python 3.11, torch 2.8) and clones the three code repos
# at the commits this package was written against.
set -euo pipefail
cd "$(dirname "$0")/.."

ENV=${ENV:-drgen}
TORCH_INDEX=${TORCH_INDEX:-}   # e.g. https://download.pytorch.org/whl/cu126 if your driver is older than CUDA 12.8

if ! conda env list | grep -q "^$ENV "; then
  conda create -y -n "$ENV" python=3.11
fi
eval "$(conda shell.bash hook)"
conda activate "$ENV"

if [ -n "$TORCH_INDEX" ]; then
  pip install torch==2.8.0 torchvision==0.23.0 --index-url "$TORCH_INDEX"
else
  pip install torch==2.8.0 torchvision==0.23.0
fi
pip install "diffusers==0.31.0" "transformers==4.54.1" "huggingface_hub[cli]>=0.34" safetensors einops \
            ftfy regex sentencepiece omegaconf easydict "numpy<2.2" imageio imageio-ffmpeg python-dotenv
# optional: exact FlashAttention-2 kernels (SDPA is the default and is also exact)
#   pip install flash-attn --no-build-isolation   && export DR_ATTN=fa2

mkdir -p third_party
clone () {  # url dir commit
  if [ ! -d "third_party/$2/.git" ]; then git clone "$1" "third_party/$2"; fi
  git -C "third_party/$2" fetch --depth 1 origin "$3" 2>/dev/null || true
  git -C "third_party/$2" checkout -q "$3"
}
clone https://github.com/krea-ai/realtime-video.git   krea_rt       acf4b7b4e1a3049a0e04782e751d12203334038d
clone https://github.com/guandeh17/Self-Forcing.git    self_forcing  33593df3e81fa3ec10239271dd2c100facac6de1
clone https://github.com/THUDM/VisionReward.git        VisionReward  511960d61a777b2008cd486a85a090ba96792a32

python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpus', torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"
echo "OK: conda activate $ENV"
