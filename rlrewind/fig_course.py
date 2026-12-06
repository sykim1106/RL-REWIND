"""Course term-project figures and table (2026-12-06): training analysis of the c_* runs (jobs_course.txt).

python fig_course.py algos    -> site/figs/course_algos.png    episode return, success rate, episode length, dev utility (5 algorithms)
python fig_course.py hparams  -> site/figs/course_hparams.png  PPO learning rate, discount factor, network size
python fig_course.py table    -> runs/eval/course_results.json test results of every c_* run (held-out TFGN seed 2)

Training curves come from TensorBoard (episode/* = mean over the last 2,000 training episodes, dev/* = deterministic
policy on the 200 dev fights). Success = the corrected trajectory has a higher utility than the uncorrected base candidate.
"""
import argparse
import glob
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / "tmp" / "mpl"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
import numpy as np  # noqa: E402

import common as C  # noqa: E402

KO = "/usr/share/fonts/truetype/nanum/NanumBarunGothic.ttf"
KO_B = "/usr/share/fonts/truetype/nanum/NanumBarunGothicBold.ttf"
for f in (KO, KO_B):
    if Path(f).exists():
        fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": fm.FontProperties(fname=KO).get_name(), "font.size": 15, "axes.unicode_minus": False,
                     "mathtext.fontset": "dejavusans",
                     "axes.linewidth": 1.1, "xtick.major.width": 1.1, "ytick.major.width": 1.1})
FIG = C.WS / "site" / "figs"
EVAL = C.RUNS / "eval" / "test_main"
COLORS = ["#0072B2", "#009E73", "#D55E00", "#CC79A7", "#E69F00"]   # Okabe-Ito, same order as fig_deck.ALGO
MARKS = ["o", "s", "^", "D", "v"]
ALGOS = [("c_ppo", "PPO"), ("c_a2c", "A2C"), ("c_sac", "SAC"), ("c_td3", "TD3"), ("c_ddpg", "DDPG")]
HPARAMS = [("c_ppo", r"기본 (lr 3e-4, $\gamma$ 0.99, 256×256)"), ("c_ppo_lr1e-4", "lr 1e-4"), ("c_ppo_lr1e-3", "lr 1e-3"),
           ("c_ppo_g090", r"$\gamma$ 0.9"), ("c_ppo_net64", "네트워크 64×64")]


def scalars(run, tag):
    """(steps in millions, values) of one TensorBoard scalar; empty arrays when the run or tag is missing.
    dev/* tags are read from dev_log.jsonl (written at every dev evaluation, independent of SB3's log interval)."""
    if tag.startswith("dev/"):
        key = {"dev/dU": "none_dU", "dev/success": "none_success", "dev/ep_len": "none_len"}[tag]
        f = C.RUNS / run / "dev_log.jsonl"
        if not f.exists():
            return np.array([]), np.array([])
        seen = {}
        for line in open(f):
            d = json.loads(line); seen[round(d["t"], -4)] = d[key]
        t = np.array(sorted(seen)); return t / 1e6, np.array([seen[k] for k in sorted(seen)])
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    xs, ys = [], []
    for d in sorted(glob.glob(str(C.RUNS / run / "tb" / "*"))):
        ea = EventAccumulator(d, size_guidance={"scalars": 0}); ea.Reload()
        if tag in ea.Tags()["scalars"]:
            for e in ea.Scalars(tag):
                xs.append(e.step); ys.append(e.value)
    o = np.argsort(xs, kind="stable")
    return np.asarray(xs)[o] / 1e6, np.asarray(ys)[o]


def smooth(y, a=0.6):
    out, m = [], None
    for v in y:
        m = v if m is None else a * m + (1 - a) * v
        out.append(m)
    return np.asarray(out)


def _style(ax, title, ylabel, better=None):
    ax.set_title(title, fontsize=17, pad=10, loc="left", fontproperties=fm.FontProperties(fname=KO_B, size=17))
    ax.set_xlabel("학습 step (백만)"); ax.set_ylabel(ylabel)
    ax.set_xlim(0, 0.52)
    ax.grid(axis="y", color="#e3e3e3", lw=0.9); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if better:
        ax.text(1.0, 1.015, better, transform=ax.transAxes, ha="right", va="bottom", fontsize=13.5, color="#444444")


def _plot(ax, runs, tag, sm=True, scale=1.0):
    for (run, name), col, mk in zip(runs, COLORS, MARKS):
        x, y = scalars(run, tag)
        if len(x) == 0:
            continue
        y = (smooth(y) if sm else y) * scale
        every = max(1, len(x) // 10)
        ax.plot(x, y, color=col, lw=2.0, marker=mk, ms=7, mec="white", mew=0.8, markevery=every, label=name, zorder=3)


def algos(out="course_algos.png"):
    fig, axes = plt.subplots(2, 2, figsize=(21, 9.6), dpi=200)
    _plot(axes[0, 0], ALGOS, "episode/return")
    _style(axes[0, 0], "(a) 에피소드 보상 합계", "보상 합계 (×10 눈금)", "↑ 높을수록 좋음")
    _plot(axes[0, 1], ALGOS, "episode/success", scale=100)
    _style(axes[0, 1], "(b) 성공률 (학습 중 교전)", "성공률 (%)", "↑ 높을수록 좋음")
    _plot(axes[1, 0], ALGOS, "episode/len")
    _style(axes[1, 0], "(c) 에피소드 길이", "step 수 (1 step = 1.28초)")
    axes[1, 0].set_ylim(4, 8)
    axes[1, 0].text(0.5, 0.2, "길이 = 교전의 첫 사망 시점까지 (데이터가 정함)\n→ 정책이 바꿀 수 없어 학습 내내 일정",
                    transform=axes[1, 0].transAxes, ha="center", va="center", fontsize=14, color="#444444")
    _plot(axes[1, 1], ALGOS, "dev/dU", sm=False)
    _style(axes[1, 1], "(d) Utility 이득 (dev 교전 200개)", "ΔU (기대 사망 수, 명)", "↑ 높을수록 좋음")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, frameon=False, fontsize=15, bbox_to_anchor=(0.5, -0.005), handlelength=2.6)
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=2.2, w_pad=2.5)
    FIG.mkdir(parents=True, exist_ok=True); fig.savefig(FIG / out, bbox_inches="tight", pad_inches=0.12); plt.close(fig)
    print(FIG / out)


def hparams(out="course_hparams.png"):
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.9), dpi=200)
    _plot(axes[0], HPARAMS, "episode/return")
    _style(axes[0], "(a) 에피소드 보상 합계", "보상 합계 (×10 눈금)", "↑ 높을수록 좋음")
    _plot(axes[1], HPARAMS, "episode/success", scale=100)
    _style(axes[1], "(b) 성공률 (학습 중 교전)", "성공률 (%)", "↑ 높을수록 좋음")
    _plot(axes[2], HPARAMS, "dev/dU", sm=False)
    _style(axes[2], "(c) Utility 이득 (dev)", "ΔU (기대 사망 수, 명)", "↑ 높을수록 좋음")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, frameon=False, fontsize=14.5, bbox_to_anchor=(0.5, -0.01), handlelength=2.6)
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=2.5)
    fig.savefig(FIG / out, bbox_inches="tight", pad_inches=0.12); plt.close(fig)
    print(FIG / out)


def _boot(x, n=10000, seed=0):
    r = np.random.default_rng(seed)
    m = x[r.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def table(out=C.RUNS / "eval" / "course_results.json"):
    base = np.load(EVAL / "base.npz")
    ub = base["U_held"]
    res = {}
    for run, name in ALGOS + HPARAMS[1:] + [("best_of_8", "REWIND best-of-8")]:
        f = EVAL / (f"rl:{run}.npz" if run.startswith("c_") else f"{run}.npz")
        if not f.exists():
            continue
        d = np.load(f)
        diff = d["U_held"] - ub
        row = {"label": name, "dU_held": _boot(diff), "success_held": _boot((diff > 0).astype(float)),
               "dU_xgb": float((d["U_indep"] - base["U_indep"]).mean()) if "U_indep" in d else None}
        rj = C.RUNS / run / "run.json"
        if rj.exists():
            r = json.load(open(rj))
            row.update(train_min=round(r.get("train_s", 0) / 60, 1), best_dev_dU=r.get("best_dev_dU"),
                       lr=r.get("lr"), gamma=r.get("gamma"), net=r.get("net"))
            x, y = scalars(run, "episode/return"); row["final_return"] = float(y[-3:].mean()) if len(y) else None
            x, y = scalars(run, "episode/len"); row["mean_len"] = float(y.mean()) if len(y) else None
            x, y = scalars(run, "episode/success"); row["final_train_success"] = float(y[-3:].mean()) if len(y) else None
        res[run] = row
    json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)
    for k, v in res.items():
        print(f'{k:16s} dU {v["dU_held"][0]:+.3f} [{v["dU_held"][1]:+.3f},{v["dU_held"][2]:+.3f}]  '
              f'success {100 * v["success_held"][0]:.1f}%  min {v.get("train_min")}  ret {v.get("final_return")}')


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["algos", "hparams", "table"])
    a = ap.parse_args()
    {"algos": algos, "hparams": hparams, "table": table}[a.what]()
