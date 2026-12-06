#!/bin/bash
# extra evaluations for ablations: reactions (opp_rand) and instruction meters (instr training / weight)
cd /mnt/ssd_7t_1/sykim1106/reinforcement_termproject/workspace/rlrewind
export TMPDIR=../tmp RLR_GRAD_CHUNK=32 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until [ -f "../runs/eval/test_main/rl:abl_nooppr.npz" ] && [ -f "../runs/eval/test_main/rl:abl_full.npz" ]; do sleep 30; done
CUDA_VISIBLE_DEVICES=3 ../.venv/bin/python -B react.py --eval-dir ../runs/eval/test_main --n 300 --K 8 --methods rl:abl_full rl:abl_nooppr > ../logs/react_abl.log 2>&1
until grep -q finished ../runs/abl_laminst2/run.json 2>/dev/null && grep -q finished ../runs/abl_instnone/run.json 2>/dev/null; do sleep 30; done
mkdir -p ../runs/eval/test_instr
CUDA_VISIBLE_DEVICES=3 ../.venv/bin/python -B evaluate.py --runs abl_full abl_instnone abl_laminst2 --instr --out ../runs/eval/test_instr > ../logs/eval_instr_abl.log 2>&1
M="base"; for r in abl_full abl_instnone abl_laminst2; do M="$M rl:$r"; for i in rally range front adc_back; do M="$M rl:$r@$i"; done; done
cp ../runs/eval/test_main/pos_base.npy ../runs/eval/test_instr/
CUDA_VISIBLE_DEVICES=3 ../.venv/bin/python -B react.py --eval-dir ../runs/eval/test_instr --no-react --n 500 --methods base --meters $M > ../logs/meters_abl.log 2>&1
echo EXTRA DONE >> ../logs/auto_eval.log
