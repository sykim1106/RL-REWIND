"""Figures for the report and the site (PNG under workspace/site/figs).

python fig.py curves --runs e1_ppo e1_sac ... --out curves_e1.png [--key none_dU]
python fig.py traj --eval-dir ../runs/eval/test_main --methods base rl:e1_ppo --wins 0 5 9 --out traj.png
python fig.py tbcurves --runs ... --tag dev/dU --out tb_dev.png      (reads the TensorBoard event files)
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/mnt/ssd_7t_1/sykim1106/reinforcement_termproject/workspace/tmp/mpl")
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
import numpy as np  # noqa: E402

import common as C  # noqa: E402

for f in ("/usr/share/fonts/truetype/nanum/NanumGothic.ttf", "/usr/share/fonts/truetype/nanum/NanumSquareRoundR.ttf"):
    if Path(f).exists():
        fm.fontManager.addfont(f)
        plt.rcParams["font.family"] = fm.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False
FIG = C.WS / "site" / "figs"
COL = {"ppo": "#1f77b4", "sac": "#d62728", "td3": "#2ca02c", "a2c": "#9467bd", "ddpg": "#ff7f0e"}


def curves(runs, out, key="none_dU", label=None):
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
    for r in runs:
        p = C.RUNS / r / "dev_log.jsonl"
        if not p.exists():
            continue
        rows = [json.loads(l) for l in open(p)]
        run = json.load(open(C.RUNS / r / "run.json"))
        x = [d["t"] / 1000 for d in rows]; y = [d[key] for d in rows]
        ax.plot(x, y, marker="o", ms=3, label=r, color=COL.get(run["algo"]) if r.startswith("e1_") else None)
    ax.axhline(0, color="gray", lw=0.8, ls="--")
    pdv = C.RUNS / "eval" / "dev" / "paired.json"
    for ref, lab, col in [("grad_greedy", "기울기 규칙 (dev)", "black"), ("best_of_8", "REWIND best-of-8 (dev)", "dimgray")]:
        f = C.RUNS / "eval" / "dev" / f"{ref}.npz"
        if f.exists() and (C.RUNS / "eval" / "dev" / "base.npz").exists():
            v = float((np.load(f)["U_rew"] - np.load(C.RUNS / "eval" / "dev" / "base.npz")["U_rew"]).mean())
            if max(ax.get_ylim()) > 0.15:
                ax.axhline(v, color=col, lw=1.0, ls=":", label=f"{lab} {v:.3f}")
    ax.set_xlabel("환경 스텝 (천)"); ax.set_ylabel(label or "dev 효용 변화 ΔU (기준 후보 대비)")
    ax.legend(fontsize=7, ncol=2); ax.grid(alpha=0.3)
    fig.tight_layout(); FIG.mkdir(parents=True, exist_ok=True); fig.savefig(FIG / out); plt.close(fig)


def tbcurves(runs, tag, out):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
    for r in runs:
        for ev in sorted((C.RUNS / r / "tb").glob("*/events.*")):
            acc = EventAccumulator(str(ev)); acc.Reload()
            if tag in acc.Tags().get("scalars", []):
                s = acc.Scalars(tag)
                ax.plot([e.step / 1000 for e in s], [e.value for e in s], label=r)
    ax.set_xlabel("환경 스텝 (천)"); ax.set_ylabel(tag); ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.tight_layout(); FIG.mkdir(parents=True, exist_ok=True); fig.savefig(FIG / out); plt.close(fig)


MAP_IMG = C.WS / "assets" / "sr_topdown_4096.png"   # ifplay.gg/alpha 3D terrain (sr.glb), top-down render, game [0,15000]^2


def traj(eval_dir, methods, wins, out, cache=C.CACHE / "test.npz", labels=None):
    """Trajectories on the ifplay.gg/alpha map (visualisation only; the SDF used in training is not drawn)."""
    from PIL import Image
    import matplotlib.patheffects as pe
    c = np.load(cache)
    bg = np.asarray(Image.open(MAP_IMG).convert("RGB"))
    d = Path(eval_dir)
    P = {m: np.load(d / f"pos_{m.replace(':', '_').replace('@', '_at_')}.npy") for m in methods}
    Uh = {m: np.load(d / f"{m}.npz")["U_held"] for m in methods}
    BLUE, RED = "#4b93e8", "#ef5b5a"                       # alpha's team colours
    stroke = [pe.Stroke(linewidth=2.6, foreground="black", alpha=0.75), pe.Normal()]
    fig, axes = plt.subplots(len(wins), len(methods), figsize=(3.1 * len(methods), 3.1 * len(wins)), dpi=160, squeeze=False)
    for r, w in enumerate(wins):
        T = int(c["T"][w]); team = c["team10"][w]; mem = c["member"][w] > 0.5
        allp = np.concatenate([P[m][w, :T][:, mem] for m in methods] + [c["pos_base"][w, 0, :T][:, mem]])
        cen = np.median(allp.reshape(-1, 2), 0)
        span = np.clip(np.percentile(np.abs(allp.reshape(-1, 2) - cen), 97) * 2.4, 1600, 6000)
        lo, hi = cen - span / 2, cen + span / 2
        for k, m in enumerate(methods):
            ax = axes[r, k]
            ax.imshow(bg, extent=[0, 15000, 0, 15000], origin="upper", interpolation="lanczos")
            p = P[m][w]
            base = c["pos_base"][w, 0]
            for u in range(10):
                col = BLUE if team[u] == 100 else RED
                a = 1.0 if mem[u] else 0.35
                if team[u] == 100 and m != "base":
                    ax.plot(base[:T, u, 0], base[:T, u, 1], color="white", lw=0.9, ls=(0, (2, 2)), alpha=0.75 * a)
                ax.plot(p[:T, u, 0], p[:T, u, 1], color=col, lw=1.5, alpha=a, path_effects=stroke if mem[u] else None)
                ax.plot(p[T - 1, u, 0], p[T - 1, u, 1], "o", color=col, ms=4, mec="black", mew=0.6, alpha=a)
                ax.plot(p[0, u, 0], p[0, u, 1], "s", color=col, ms=3, mec="black", mew=0.5, alpha=a)
            ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_xticks([]); ax.set_yticks([])
            ax.text(0.03, 0.96, f"U = {Uh[m][w]:+.2f}", transform=ax.transAxes, va="top", fontsize=8, color="white",
                    bbox=dict(facecolor="black", alpha=0.55, lw=0))
            if r == 0:
                ax.set_title((labels or methods)[k], fontsize=9)
    fig.tight_layout(); FIG.mkdir(parents=True, exist_ok=True); fig.savefig(FIG / out); plt.close(fig)


def bars(summary, methods, key, out, ylabel, labels=None):
    s = json.load(open(summary))
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=150)
    xs = np.arange(len(methods))
    m = [s[x][key][0] for x in methods]; lo = [s[x][key][1] for x in methods]; hi = [s[x][key][2] for x in methods]
    ax.bar(xs, m, yerr=[np.array(m) - lo, np.array(hi) - m], capsize=3, color="#4a78c2")
    ax.set_xticks(xs); ax.set_xticklabels(labels or methods, rotation=30, ha="right", fontsize=8)
    ax.axhline(0, color="gray", lw=0.8); ax.set_ylabel(ylabel); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); FIG.mkdir(parents=True, exist_ok=True); fig.savefig(FIG / out); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--key", default="none_dU")
    ap.add_argument("--tag", default="dev/dU")
    ap.add_argument("--eval-dir")
    ap.add_argument("--methods", nargs="*")
    ap.add_argument("--labels", nargs="*")
    ap.add_argument("--wins", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--summary")
    ap.add_argument("--ylabel", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "curves":
        curves(a.runs, a.out, a.key, a.ylabel or None)
    elif a.cmd == "tbcurves":
        tbcurves(a.runs, a.tag, a.out)
    elif a.cmd == "traj":
        traj(a.eval_dir, a.methods, a.wins, a.out, labels=a.labels)
    elif a.cmd == "bars":
        bars(a.summary, a.methods, a.key, a.out, a.ylabel, a.labels)
