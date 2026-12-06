#!/bin/bash
# evaluate every finished run (run.json has "finished") that has no test npz yet
cd /mnt/ssd_7t_1/sykim1106/reinforcement_termproject/workspace/rlrewind
export TMPDIR=../tmp RLR_GRAD_CHUNK=32 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
todo=()
for d in ../runs/e1_* ../runs/v2_* ../runs/abl_* ../runs/v4_ppo_s* ../runs/v4_sac; do
  n=$(basename $d); [ -f "$d/run.json" ] || continue
  grep -q finished $d/run.json || continue
  [ -f "../runs/eval/test_main/rl:$n.npz" ] && continue
  todo+=($n)
done
echo "todo: ${todo[@]}"
[ ${#todo[@]} -eq 0 ] && exit 0
CUDA_VISIBLE_DEVICES=${GPU:-3} ../.venv/bin/python -B evaluate.py --runs ${todo[@]} --out ../runs/eval/test_main 2>&1 | grep -E "^rl|Error"
