"""Tiny job runner: python runner.py jobs.txt --slots 2 2 3 3
Each line of jobs.txt is the argument string for train.py (name taken from --name). Skips jobs whose run.json has 'finished'.
"""
import argparse
import json
import os
import shlex
import subprocess
import time
from pathlib import Path

import common as C

ap = argparse.ArgumentParser()
ap.add_argument("jobs")
ap.add_argument("--slots", nargs="+", type=int, default=[2, 3])
a = ap.parse_args()
jobs = [l.strip() for l in open(a.jobs) if l.strip() and not l.startswith("#")]


def done(j):
    name = shlex.split(j)[shlex.split(j).index("--name") + 1]
    p = C.RUNS / name / "run.json"
    return p.exists() and "finished" in json.load(open(p))


free = list(a.slots)
retries = {}
running = []
queue = [j for j in jobs if not done(j)]
env = dict(os.environ, TMPDIR=str(C.WS / "tmp"), PYTHONDONTWRITEBYTECODE="1")
(C.WS / "logs").mkdir(exist_ok=True)
while queue or running:
    for p, gpu, j in list(running):
        if p.poll() is not None:
            running.remove((p, gpu, j)); free.append(gpu)
            name = shlex.split(j)[shlex.split(j).index("--name") + 1]
            logtxt = open(C.WS / "logs" / f"train_{name}.log").read()
            if p.returncode != 0 and "OutOfMemory" in logtxt and retries.get(j, 0) < 3:
                retries[j] = retries.get(j, 0) + 1
                import shutil
                shutil.rmtree(C.RUNS / name, ignore_errors=True)
                queue.append(j)
                print(time.strftime("%H:%M:%S"), "OOM requeue", retries[j], j, flush=True)
                time.sleep(60)
                continue
            print(time.strftime("%H:%M:%S"), "done", p.returncode, j, flush=True)
    while queue and free:
        j = queue.pop(0); gpu = free.pop(0)
        name = shlex.split(j)[shlex.split(j).index("--name") + 1]
        log = open(C.WS / "logs" / f"train_{name}.log", "w")
        p = subprocess.Popen([str(C.WS / ".venv/bin/python"), "-B", "train.py", *shlex.split(j)], stdout=log, stderr=subprocess.STDOUT,
                             env=dict(env, CUDA_VISIBLE_DEVICES=str(gpu)), cwd=str(C.WS / "rlrewind"))
        running.append((p, gpu, j))
        print(time.strftime("%H:%M:%S"), "start gpu", gpu, j, flush=True)
    time.sleep(10)
print("all done", flush=True)
