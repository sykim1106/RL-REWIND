#!/bin/bash
# loop: evaluate finished runs, rebuild tables and site, until no runner/train is alive
cd /mnt/ssd_7t_1/sykim1106/reinforcement_termproject/workspace/rlrewind
while true; do
  GPU=3 ./eval_pending.sh >> ../logs/auto_eval.log 2>&1
  python3 final_tables.py > /dev/null 2>> ../logs/auto_eval.log
  ../.venv/bin/python -B build_site.py >> ../logs/auto_eval.log 2>&1
  if ! pgrep -f "[t]rain.py" > /dev/null && ! pgrep -f "[r]unner.py" > /dev/null; then
    GPU=3 ./eval_pending.sh >> ../logs/auto_eval.log 2>&1
    python3 final_tables.py > /dev/null; ../.venv/bin/python -B build_site.py >> ../logs/auto_eval.log 2>&1
    echo "ALL DONE $(date)" >> ../logs/auto_eval.log; break
  fi
  sleep 300
done
