#!/bin/bash
# After runner.py ../jobs_course.txt ends: evaluate every c_* run on the 500 test fights, then the course table and figures.
cd "$(dirname "$0")"
export TMPDIR=../tmp TF_CPP_MIN_LOG_LEVEL=3 RLR_GRAD_CHUNK=32 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while pgrep -f "[r]unner.py ../jobs_course.txt" > /dev/null; do sleep 60; done
runs=$(for d in ../runs/c_*; do grep -q finished $d/run.json 2>/dev/null && basename $d; done)
echo "evaluate: $runs"
CUDA_VISIBLE_DEVICES=${GPU:-3} ../.venv/bin/python -B evaluate.py --runs $runs --out ../runs/eval/test_main 2>&1 | grep -E "^rl|Error|error"
../.venv/bin/python -B fig_course.py table 2>&1 | grep -v -E 'oneDNN|cpu_feature|absl|AVX'
../.venv/bin/python -B fig_course.py algos 2>&1 | grep -v -E 'oneDNN|cpu_feature|absl|AVX'
../.venv/bin/python -B fig_course.py hparams 2>&1 | grep -v -E 'oneDNN|cpu_feature|absl|AVX'
echo PIPELINE_DONE
