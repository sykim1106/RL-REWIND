"""Course term-project figures and table: training analysis of the runs of jobs_final.txt (final protocol, 2026-12-08).

python fig_course.py algos    -> site/figs/course_algos.png    episode return, success rate, episode length, dev utility (5 algorithms x 3 seeds)
python fig_course.py hparams  -> site/figs/course_hparams.png  PPO learning rate, discount factor, network size
python fig_course.py obs      -> site/figs/course_obs.png      dev utility without / with the action-gradient observation
python fig_course.py table    -> runs/eval/course_results.json test results (cache/test2.npz, held-out TFGN seed 2)

Training curves come from TensorBoard (episode/* = mean over the last 2,000 training episodes) and dev_log.jsonl (dev/* =
deterministic policy on the 200 dev fights of cache/dev_clean.npz). Lines = mean of the three training seeds, band = min to max.
Success = the corrected trajectory has a higher utility than the uncorrected base candidate.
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
ALGOS = [("ppo", "PPO"), ("a2c", "A2C"), ("sac", "SAC"), ("td3", "TD3"), ("ddpg", "DDPG")]
SEEDS = ["", "_s1", "_s2"]                                          # training seeds 0, 1, 2
HPARAMS = [("c_ppo", r"기본 (lr 3e-4, $\gamma$ 0.99, 256×256)"), ("c_ppo_lr1e-4", "lr 1e-4"), ("c_ppo_lr1e-3", "lr 1e-3"),
           ("c_ppo_g090", r"$\gamma$ 0.9"), ("c_ppo_net64", "네트워크 64×64")]
# Gradient updates in 500k environment steps with 256 envs (train.py make_model): PPO 62 rollouts x 4 minibatches x 10 epochs,
# A2C one update per 8 x 256 steps, off-policy 16 updates per vector step after 10,000 warm-up steps.
UPDATES = {"ppo": 2480, "a2c": 245, "sac": 30640, "td3": 30640, "ddpg": 30640}


def seeds_of(algo):
    return [f"c_{algo}{x}" for x in SEEDS if (C.RUNS / f"c_{algo}{x}" / "run.json").exists()]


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


GRID = np.linspace(0.03, 0.5, 48)


def _mean_band(runs, tag, sm, scale):
    """Seed mean and min-max band of one scalar on a common step grid (million steps)."""
    ys = []
    for r in runs:
        x, y = scalars(r, tag)
        if len(x) < 2:
            continue
        y = (smooth(y) if sm else y) * scale
        ys.append(np.interp(GRID, x, y, left=np.nan))
    if not ys:
        return None
    ys = np.asarray(ys)
    return np.nanmean(ys, 0), np.nanmin(ys, 0), np.nanmax(ys, 0)


def _plot(ax, groups, tag, sm=True, scale=1.0):
    """groups: [(label, [run names of the seeds])]."""
    for i, ((name, runs), col, mk) in enumerate(zip(groups, COLORS, MARKS)):
        r = _mean_band(runs, tag, sm, scale)
        if r is None:
            continue
        m, lo, hi = r
        if len(runs) > 1:
            ax.fill_between(GRID, lo, hi, color=col, alpha=0.16, lw=0, zorder=2)
        ax.plot(GRID, m, color=col, lw=2.0, marker=mk, ms=7, mec="white", mew=0.8, markevery=(i, 5), label=name, zorder=3)


def _dev_ref(ax, label=True):
    """Dashed reference lines: methods without learning on the same dev fights (reward-model utility gain over base)."""
    d = C.RUNS / "eval" / "dev"
    if not (d / "base.npz").exists():
        return
    ub = np.load(d / "base.npz")["U_rew"]
    for f, lab, va in [("grad_greedy", "Gradient rule (학습 없음)", "bottom"), ("best_of_8", "REWIND best-of-8", "top")]:
        if (d / f"{f}.npz").exists():
            v = float((np.load(d / f"{f}.npz")["U_rew"] - ub).mean())
            ax.axhline(v, color="#666666", lw=1.2, ls="--", zorder=1)
            if label:   # the higher line is labelled above it, the lower line below it
                ax.text(0.012, v + (0.003 if va == "bottom" else -0.004), f"{lab} {v:+.3f}", fontsize=12.5, color="#444444", va=va, ha="left")


def _legend(fig, h, lab, extra, fs, y):
    """Series legend plus the non-series marks (seed band, reference lines) so every mark on the figure is named."""
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    for kind, text in extra:
        h.append(Patch(color="#888888", alpha=0.3, lw=0) if kind == "band" else Line2D([], [], color="#666666", lw=1.2, ls="--"))
        lab.append(text)
    fig.legend(h, lab, loc="lower center", ncol=len(lab), frameon=False, fontsize=fs, bbox_to_anchor=(0.5, y), handlelength=2.6, columnspacing=1.6)


def algos(out="course_algos.png"):
    G = [(name, seeds_of(a)) for a, name in ALGOS]
    fig, axes = plt.subplots(2, 2, figsize=(21, 9.6), dpi=200)
    _plot(axes[0, 0], G, "episode/return")
    _style(axes[0, 0], "(a) 에피소드 보상 합계", "보상 합계 (×10 눈금)", "↑ 높을수록 좋음")
    _plot(axes[0, 1], G, "episode/success", scale=100)
    _style(axes[0, 1], "(b) 성공률 (학습 중 교전)", "성공률 (%)", "↑ 높을수록 좋음")
    _plot(axes[1, 0], G, "episode/len")
    _style(axes[1, 0], "(c) 에피소드 길이", "step 수 (1 step = 1.28초)")
    axes[1, 0].set_ylim(4, 8)
    axes[1, 0].text(0.5, 0.2, "다섯 알고리즘의 선이 5.7 step에서 겹침\n길이 = 교전의 첫 사망 시점까지 (데이터가 정함) → 정책이 바꿀 수 없음",
                    transform=axes[1, 0].transAxes, ha="center", va="center", fontsize=14, color="#444444")
    _plot(axes[1, 1], G, "dev/dU", sm=False)
    _style(axes[1, 1], "(d) Utility 이득 (val 교전 200개)", "ΔU (기대 사망 수, 명)", "↑ 높을수록 좋음")
    h, lab = axes[0, 0].get_legend_handles_labels()
    _legend(fig, h, lab, [("band", "띠 = 시드 3개 최소 ~ 최대")], 15, -0.005)
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=2.2, w_pad=2.5)
    FIG.mkdir(parents=True, exist_ok=True); fig.savefig(FIG / out, bbox_inches="tight", pad_inches=0.12); plt.close(fig)
    print(FIG / out)


def hparams(out="course_hparams.png"):
    G = [(lab, seeds_of("ppo") if r == "c_ppo" else [r]) for r, lab in HPARAMS]
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.9), dpi=200)
    _plot(axes[0], G, "episode/return")
    _style(axes[0], "(a) 에피소드 보상 합계", "보상 합계 (×10 눈금)", "↑ 높을수록 좋음")
    _plot(axes[1], G, "episode/success", scale=100)
    _style(axes[1], "(b) 성공률 (학습 중 교전)", "성공률 (%)", "↑ 높을수록 좋음")
    _plot(axes[2], G, "dev/dU", sm=False)
    _style(axes[2], "(c) Utility 이득 (val)", "ΔU (기대 사망 수, 명)", "↑ 높을수록 좋음")
    h, lab = axes[0].get_legend_handles_labels()
    _legend(fig, h, lab, [("band", "띠 = 기본 설정 시드 3개 최소 ~ 최대")], 13.5, -0.01)
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=2.5)
    fig.savefig(FIG / out, bbox_inches="tight", pad_inches=0.12); plt.close(fig)
    print(FIG / out)


def obs(out="course_obs.png"):
    """Dev utility gain without (a) and with (b) the action-gradient observation; everything else identical."""
    fig, axes = plt.subplots(1, 2, figsize=(17.5, 6.0), dpi=200, sharey=True)
    _plot(axes[0], [(name, [f"c_{a}_nograd"]) for a, name in ALGOS], "dev/dU", sm=False)
    _style(axes[0], "(a) action gradient 관측 없음 (시드 0)", "ΔU (val 교전 200개, 명)", "↑ 높을수록 좋음")
    _plot(axes[1], [(name, seeds_of(a)) for a, name in ALGOS], "dev/dU", sm=False)
    _style(axes[1], "(b) action gradient 관측 있음 (시드 3개 평균)", "", "↑ 높을수록 좋음")
    for i, ax in enumerate(axes):   # reference lines in both panels, labels only in (a) where no curve is near them
        _dev_ref(ax, label=(i == 0)); ax.axhline(0, color="#999999", lw=0.9, zorder=1)
    axes[1].tick_params(labelleft=True)
    h, lab = axes[1].get_legend_handles_labels()
    _legend(fig, h, lab, [("band", "띠 = 시드 3개 최소 ~ 최대"), ("ref", "점선 = 학습 없는 방법 (위 Gradient rule, 아래 best-of-8)")], 14, -0.01)
    fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=2.5)
    fig.savefig(FIG / out, bbox_inches="tight", pad_inches=0.12); plt.close(fig)
    print(FIG / out)


def _boot(x, n=10000, seed=0):
    r = np.random.default_rng(seed)
    m = x[r.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def _run_row(run, base):
    """Test numbers of one run. Success = strictly higher utility than base; success_ge also counts ties."""
    f = EVAL / f"rl:{run}.npz"
    if not f.exists():
        return None
    d = np.load(f); diff = d["U_held"] - base["U_held"]
    row = {"dU_held": _boot(diff), "success_held": _boot((diff > 0).astype(float)), "success_ge": float((diff >= 0).mean()),
           "dU_rew": float((d["U_rew"] - base["U_rew"]).mean()),
           "dU_xgb": float((d["U_indep"] - base["U_indep"]).mean()) if "U_indep" in d else None}
    rj = C.RUNS / run / "run.json"
    if rj.exists():
        r = json.load(open(rj))
        row.update(train_min=round(r.get("train_s", 0) / 60, 1), best_dev_dU=r.get("best_dev_dU"), seed=r.get("seed"),
                   lr=r.get("lr"), gamma=r.get("gamma"), net=r.get("net"))
        dl = C.RUNS / run / "dev_log.jsonl"
        if dl.exists():
            rows = [json.loads(line) for line in open(dl)]
            row["best_step"] = int(max(rows, key=lambda q: q["none_dU"])["t"])
        x, y = scalars(run, "episode/return"); row["final_return"] = float(y[-3:].mean()) if len(y) else None
        x, y = scalars(run, "episode/len"); row["mean_len"] = float(y.mean()) if len(y) else None
        x, y = scalars(run, "episode/success"); row["final_train_success"] = float(y[-3:].mean()) if len(y) else None
    return row


def table(out=C.RUNS / "eval" / "course_results.json"):
    from scipy import stats
    base = np.load(EVAL / "base.npz")
    res = {"algos": {}, "hparams": {}, "nograd": {}, "baselines": {}}
    per_seed = {}
    for a, name in ALGOS:
        rows = {r: _run_row(r, base) for r in seeds_of(a)}
        rows = {k: v for k, v in rows.items() if v}
        if not rows:
            continue
        g = np.array([v["dU_held"][0] for v in rows.values()]); per_seed[a] = g
        su = np.array([v["success_held"][0] for v in rows.values()])
        U_mean = np.mean([np.load(EVAL / f"rl:{r}.npz")["U_held"] for r in rows], 0)          # seed-averaged utility per fight
        res["algos"][a] = {"label": name, "runs": rows, "dU_mean": float(g.mean()), "dU_std": float(g.std(ddof=1)) if len(g) > 1 else None,
                           "dU_min": float(g.min()), "dU_max": float(g.max()), "success_mean": float(su.mean()),
                           "success_min": float(su.min()), "success_max": float(su.max()),
                           "dU_seedavg_ci": _boot(U_mean - base["U_held"]),
                           "final_return_mean": float(np.mean([v["final_return"] for v in rows.values()])),
                           "dU_xgb_mean": float(np.mean([v["dU_xgb"] for v in rows.values()])),
                           "dU_rew_mean": float(np.mean([v["dU_rew"] for v in rows.values()])), "updates": UPDATES[a]}
        ng = _run_row(f"c_{a}_nograd", base)
        if ng:
            res["nograd"][a] = ng
    for a in per_seed:                                         # Welch t-test across training seeds against PPO
        if a != "ppo" and len(per_seed[a]) > 1 and len(per_seed.get("ppo", [])) > 1:
            t = stats.ttest_ind(per_seed[a], per_seed["ppo"], equal_var=False)
            res["algos"][a]["vs_ppo"] = {"diff": float(per_seed[a].mean() - per_seed["ppo"].mean()), "p_welch": float(t.pvalue)}
    for run, name in HPARAMS[1:]:
        r = _run_row(run, base)
        if r:
            r["label"] = name; res["hparams"][run] = r
    for m in ["best_of_8", "best_of_32", "best_of_8_ally", "grad_greedy", "grad_greedy+select8", "cem", "rl+select8:c_ppo"]:
        f = EVAL / f"{m}.npz"
        if not f.exists():
            continue
        d = np.load(f); diff = d["U_held"] - base["U_held"]
        res["baselines"][m] = {"dU_held": _boot(diff), "success_held": _boot((diff > 0).astype(float)), "success_ge": float((diff >= 0).mean()),
                               "keeps_base": float((d["choice"] == 0).mean()) if "choice" in d else None,
                               "dU_xgb": float((d["U_indep"] - base["U_indep"]).mean()) if "U_indep" in d else None}
    json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)
    for a, v in res["algos"].items():
        print(f'{a:5s} dU seeds {[round(r["dU_held"][0], 3) for r in v["runs"].values()]} mean {v["dU_mean"]:+.3f} std {v["dU_std"]}  '
              f'success {100 * v["success_mean"]:.1f}%  ret {v["final_return_mean"]:.2f}  vsPPO {v.get("vs_ppo")}')
    for k in ("hparams", "nograd", "baselines"):
        for n, v in res[k].items():
            print(f'{k:9s} {n:22s} dU {v["dU_held"][0]:+.3f} [{v["dU_held"][1]:+.3f},{v["dU_held"][2]:+.3f}] success {100 * v["success_held"][0]:.1f}% (>=: {100 * v["success_ge"]:.1f}%)')


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["algos", "hparams", "obs", "table"])
    a = ap.parse_args()
    {"algos": algos, "hparams": hparams, "obs": obs, "table": table}[a.what]()
