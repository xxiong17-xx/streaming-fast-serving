set -e
eval "$(conda shell.bash hook)"
cd ~/dev/test/dr_val
conda activate drgen
python scripts/s2_decode_drafts.py --root runs/step2 --variants dr_B_t625 dr_A_t833 dr_C_t625 > runs/drafts.log 2>&1
echo "== drafts done"
python scripts/s2_grid.py --set rv --layout split > runs/grid_rv.log 2>&1
echo "== rv grid done"
conda activate dreval
CUDA_VISIBLE_DEVICES=0 python scripts/s2_eval_flow.py --root runs/step2 > runs/eval_flow_rv.log 2>&1 & P=$!
CUDA_VISIBLE_DEVICES=1 python scripts/s2_eval_vbench.py --root runs/step2 > runs/eval_vbench_rv.log 2>&1
wait $P
conda activate vr
CUDA_VISIBLE_DEVICES=0 python scripts/s2_eval_visionreward.py --root runs/step2 --shard 0 --num_shards 2 > runs/eval_vr0_rv.log 2>&1 & P=$!
CUDA_VISIBLE_DEVICES=1 python scripts/s2_eval_visionreward.py --root runs/step2 --shard 1 --num_shards 2 > runs/eval_vr1_rv.log 2>&1
wait $P
echo "== eval done"
conda activate drgen
python scripts/s2_summarize.py --root runs/step2 > runs/summarize_rv.log 2>&1
echo "== summary done"
python scripts/s3_timing.py --dev13 cuda:0 --dev14 cuda:1 > runs/timing2.log 2>&1
echo "== ALL DONE"
