"""Paired comparisons on the same test windows (bootstrap over windows, 2,000 resamples, seed 0).

python paired.py --eval-dir ../runs/eval/test_main --ref base --methods best_of_8 rl:v2_ppo ... [--key U_held] [--out paired.json]
Prints mean(method - ref) with 95 % CI and P(method > ref) per window.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def load(d, m, key):
    return np.load(Path(d) / f"{m}.npz")[key]


def boot_diff(a, b, n=2000, seed=0):
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), float((d > 0).mean())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--key", default="U_held")
    ap.add_argument("--out")
    a = ap.parse_args()
    ref = load(a.eval_dir, a.ref, a.key)
    res = {}
    for m in a.methods:
        try:
            x = load(a.eval_dir, m, a.key)
        except FileNotFoundError:
            continue
        r = boot_diff(x, ref)
        res[m] = {"mean": r[0], "lo": r[1], "hi": r[2], "p_win": r[3]}
        print(f"{m:28s} - {a.ref:14s} {a.key}: {r[0]:+.4f} [{r[1]:+.4f}, {r[2]:+.4f}]  win {r[3] * 100:.1f}%")
    if a.out:
        p = Path(a.out)
        old = json.load(open(p)) if p.exists() else {}
        old[f"{a.key}|{a.ref}"] = res
        json.dump(old, open(p, "w"), indent=1)
