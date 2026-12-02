#!/bin/bash
set -e
source "$(conda info --base)/etc/profile.d/conda.sh"
cd ~/dev/test/dr_val
V="d14_k2_h833_r625_fn833_re_ff13re d14_k2_h833_r625_fn937_re_ff13re"

# 0. 确认每个变体都生成完了 88 个视频
for v in $V; do
  n=$(ls runs/vbench/videos/$v/*.mp4 2>/dev/null | wc -l)
  echo "$v: $n/88"
  [ "$n" -eq 88 ] || { echo "!! $v 还没生成完，先等生成结束"; exit 1; }
done

# 1. VBench + 光流（dreval）
conda activate dreval
# 不加 --variants：新变体算全部 16 个维度；已算过的会跳过；
# 如果 detectron2 已装好，旧变体缺的 4 个语义维度也会一并补上
python scripts/s4_vbench_std.py --root runs/vbench
python scripts/s2_eval_flow.py  --root runs/vbench --variants $V
conda deactivate

# 2. VisionReward（vr）
conda activate vr
python scripts/s2_eval_visionreward.py --root runs/vbench --prompts runs/vbench/prompts.json \
    --vr_repo third_party/VisionReward --variants $V
conda deactivate

# 3. 汇总报告（dreval）
conda activate dreval
python scripts/s4_report.py --root runs/vbench
echo "== ALL EVAL DONE"
