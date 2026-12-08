#!/bin/bash
# Final protocol (2026-12-08). Evaluate on cache/test2.npz (never used during development); dev = cache/dev_clean.npz.
#   bash final_pipeline.sh baselines   methods without a trained policy (can run while training is going on)
#   bash final_pipeline.sh policies    every run of ../jobs_final.txt, reactions, instruction meters
# GPU: env GPU (default 3). Logs: ../logs/final_*.log
cd "$(dirname "$0")"
export TMPDIR=../tmp TF_CPP_MIN_LOG_LEVEL=3 RLR_GRAD_CHUNK=32 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=${GPU:-3}
PY="../.venv/bin/python -B"; EV=../runs/eval/test_main; EI=../runs/eval/test_instr
F='oneDNN|cpu_feature|absl|AVX|Warning|warn'
set -e -o pipefail
if [ "$1" = baselines ]; then
  $PY evaluate.py --baselines --ally-only --greedy --greedy-select --cem --out $EV 2>&1 | grep -v -E "$F"
  $PY evaluate.py --baselines --greedy --cache ../cache/dev_clean.npz --out ../runs/eval/dev 2>&1 | grep -v -E "$F"
  echo BASELINES_DONE
elif [ "$1" = policies ]; then
  runs=$(grep -v '^#' ../jobs_final.txt | sed 's/.*--name \([^ ]*\).*/\1/' | grep -v '^c_ppo$' | tr '\n' ' ')
  for r in c_ppo $runs; do grep -q finished ../runs/$r/run.json || { echo "not finished: $r"; exit 1; }; done
  $PY evaluate.py --runs c_ppo --select-runs c_ppo --instr --out $EV 2>&1 | grep -v -E "$F"
  $PY evaluate.py --runs $runs --out $EV 2>&1 | grep -v -E "$F"
  # opponents regenerated 8 times by the time-causal generator (first 300 test fights)
  $PY react.py --eval-dir $EV --n 300 --K 8 --methods base best_of_8 best_of_32 cem grad_greedy grad_greedy+select8 \
      rl:c_ppo rl+select8:c_ppo rl:a_nooppr 2>&1 | grep -v -E "$F" | tail -40
  # instruction compliance with the hand-written meters: main model, and models trained without instructions / with a larger weight
  M="base rl:c_ppo"; for i in rally range front adc_back; do M="$M rl:c_ppo@$i"; done
  $PY react.py --eval-dir $EV --no-react --n 500 --methods base --meters $M 2>&1 | grep -v -E "$F" | tail -30
  mkdir -p $EI; cp $EV/pos_base.npy $EI/
  $PY evaluate.py --runs c_ppo a_instnone a_laminst2 --instr --out $EI 2>&1 | grep -v -E "$F"
  M="base"; for r in c_ppo a_instnone a_laminst2; do M="$M rl:$r"; for i in rally range front adc_back; do M="$M rl:$r@$i"; done; done
  $PY react.py --eval-dir $EI --no-react --n 500 --methods base --meters $M 2>&1 | grep -v -E "$F" | tail -30
  echo POLICIES_DONE
fi
