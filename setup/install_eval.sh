#!/usr/bin/env bash
# Two separate eval envs, so their pinned versions never touch the generation env.
#   dreval : VBench (6 quality dims) + torchvision RAFT + pyiqa MUSIQ
#   vr     : VisionReward-Video (CogVLM2-Video, needs transformers 4.42 / torch 2.1)
# Run from dr_val/:   bash setup/install_eval.sh            (both)
#                     ONLY=dreval bash setup/install_eval.sh (one)
set -euo pipefail
cd "$(dirname "$0")/.."
eval "$(conda shell.bash hook)"
ONLY=${ONLY:-all}

if [ "$ONLY" = all ] || [ "$ONLY" = dreval ]; then
  conda env list | grep -q "^dreval " || conda create -y -n dreval python=3.10
  conda activate dreval
  pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
  pip install vbench pyiqa imageio imageio-ffmpeg "numpy<2"
  pip install "setuptools<70"   # OpenAI CLIP (used by VBench/pyiqa) still imports pkg_resources.packaging
  # VBench downloads its own weights (DINO, CLIP, AMT, RAFT, LAION aesthetic, MUSIQ) on first use
  # full VBench (object_class / multiple_objects / color / spatial_relationship use GRiT -> detectron2)
  pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git' \
    || echo "detectron2 failed: the 4 GRiT dimensions will be blank in s4_vbench_std.py"
  python -c "import vbench, pyiqa, torchvision; print('dreval OK')"
  conda deactivate
fi

if [ "$ONLY" = all ] || [ "$ONLY" = vr ]; then
  conda env list | grep -q "^vr " || conda create -y -n vr python=3.10
  conda activate vr
  pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
  pip install xformers==0.0.22.post7 --index-url https://download.pytorch.org/whl/cu121
  pip install "transformers==4.42.4" decord einops "timm>=0.9.16" sentencepiece accelerate \
              "pytorchvideo==0.1.5" loguru "numpy<2" "huggingface_hub[cli]"
  # ~26 GB, cached under ~/.cache/huggingface
  huggingface-cli download THUDM/VisionReward-Video
  python -c "import transformers, decord; print('vr OK')"
  conda deactivate
fi
