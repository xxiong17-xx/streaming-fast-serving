set -e
eval "$(conda shell.bash hook)"
cd ~/dev/test/dr_val

conda activate dreval
CUDA_VISIBLE_DEVICES=0 python scripts/s2_eval_flow.py --root runs/step2 > runs/eval_flow.log 2>&1 & P=$!
CUDA_VISIBLE_DEVICES=1 python scripts/s2_eval_vbench.py --root runs/step2 > runs/eval_vbench.log 2>&1
wait $P
echo "== flow + vbench done"

conda activate vr
CUDA_VISIBLE_DEVICES=0 python scripts/s2_eval_visionreward.py --root runs/step2 --shard 0 --num_shards 2 > runs/eval_vr0.log 2>&1 & P=$!
CUDA_VISIBLE_DEVICES=1 python scripts/s2_eval_visionreward.py --root runs/step2 --shard 1 --num_shards 2 > runs/eval_vr1.log 2>&1
wait $P
echo "== visionreward done"

conda activate drgen
python scripts/s2_summarize.py --root runs/step2 > runs/summarize.log 2>&1
echo "== summary done"
