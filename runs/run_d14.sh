set -e
eval "$(conda shell.bash hook)"
cd ~/dev/test/dr_val
conda activate drgen
python scripts/s2_grid.py --set d14 --layout split > runs/grid_d14.log 2>&1
echo "== d14 grid done"
python scripts/s2_decode_drafts.py --root runs/step2 --variants d14_k1_r625 d14_k1_r625_cn833 > runs/drafts_d14.log 2>&1
conda activate dreval
CUDA_VISIBLE_DEVICES=0 python scripts/s2_eval_flow.py --root runs/step2 > runs/eval_flow_d14.log 2>&1 & P=$!
CUDA_VISIBLE_DEVICES=1 python scripts/s2_eval_vbench.py --root runs/step2 > runs/eval_vbench_d14.log 2>&1
wait $P
conda activate vr
CUDA_VISIBLE_DEVICES=0 python scripts/s2_eval_visionreward.py --root runs/step2 --shard 0 --num_shards 2 > runs/eval_vr0_d14.log 2>&1 & P=$!
CUDA_VISIBLE_DEVICES=1 python scripts/s2_eval_visionreward.py --root runs/step2 --shard 1 --num_shards 2 > runs/eval_vr1_d14.log 2>&1
wait $P
echo "== eval done"
conda activate drgen
python scripts/s2_summarize.py --root runs/step2 > runs/summarize_d14.log 2>&1
python scripts/s3_timing.py --from_json runs/step3/timing.json > runs/timing_d14.log 2>&1
echo "== ALL DONE"
