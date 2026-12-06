"""Presentation figures (deck version, 2026-11-30 revision). Output under workspace/site/figs.

python fig_deck.py curves                 -> learning_curves.png   (dev ΔU, the dev/dU scalar also written to TensorBoard)
python fig_deck.py traj  --wins W1 W2 W3  -> traj_examples.png     (static, larger labels, colour legend, row labels)
python fig_deck.py gif   --wins W1 W2 W3  -> traj_anim_{1,2,3}.gif (one teamfight per GIF, four methods side by side)
Methods and windows are those of the report: base, best_of_8, rl:v4_ppo, rl+select8:v4_ppo on test windows
(largest, median and 6th-smallest RL gain over base, U_held).
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/mnt/ssd_7t_1/sykim1106/reinforcement_termproject/workspace/tmp/mpl")
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402

import common as C  # noqa: E402

KO = "/usr/share/fonts/truetype/nanum/NanumBarunGothic.ttf"
KO_B = "/usr/share/fonts/truetype/nanum/NanumBarunGothicBold.ttf"
for f in (KO, KO_B):
    if Path(f).exists():
        fm.fontManager.addfont(f)
plt.rcParams["axes.unicode_minus"] = False
FIG = C.WS / "site" / "figs"
EVAL = C.RUNS / "eval" / "test_main"
MAP_IMG = C.WS / "assets" / "sr_topdown_4096.png"   # ifplay.gg/alpha 3D terrain (sr.glb), top-down render, game [0,15000]^2
METHODS = ["base", "best_of_8", "rl:v4_ppo", "rl+select8:v4_ppo"]
LABELS = ["Base 후보", "REWIND best-of-8", "RL (후보 1개)", "REWIND 후보 8개 + RL"]
ROWS = ["RL 이득 최대", "RL 이득 중앙값", "RL 이득 하위"]
BLUE, RED = "#4b93e8", "#ef5b5a"                       # alpha's team colours
ASPECT = 1.45                                           # panel width / height
FRAME_S = 0.128                                         # one frame = 1.28 s / 10


# ---------------------------------------------------------------- learning curves (paper style)
ALGO = [("ppo", "PPO", "#0072B2", "o"), ("a2c", "A2C", "#009E73", "s"), ("sac", "SAC", "#D55E00", "^"),
        ("td3", "TD3", "#CC79A7", "D"), ("ddpg", "DDPG", "#E69F00", "v")]


def _dev(run):
    rows = [json.loads(line) for line in open(C.RUNS / run / "dev_log.jsonl")]
    seen = {}
    for d in rows:                                     # last entry per step (the final save repeats the last step)
        seen[round(d["t"], -4)] = d["none_dU"]
    t = np.array(sorted(seen)); return t / 1e6, np.array([seen[k] for k in sorted(seen)])


def curves(out="learning_curves.png"):
    plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 15, "axes.linewidth": 1.1,
                         "xtick.major.width": 1.1, "ytick.major.width": 1.1, "mathtext.fontset": "dejavusans"})
    dev = C.RUNS / "eval" / "dev"
    base = np.load(dev / "base.npz")["U_rew"]
    ref8 = float((np.load(dev / "best_of_8.npz")["U_rew"] - base).mean())
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6), dpi=200, sharey=True)
    panels = [("e1", "(a) Observation without action gradient (v1)"),
              ("v2", r"(b) Observation with action gradient $\partial U/\partial a$ (v2)")]
    for ax, (ver, title) in zip(axes, panels):
        for key, name, col, mk in ALGO:
            x, y = _dev(f"{ver}_{key}")
            ax.plot(x, y, color=col, lw=2.2, marker=mk, ms=6.5, mec="white", mew=0.8, label=name, zorder=3)
        if ver == "v2":
            x, y = _dev("v4_ppo")
            ax.plot(x, y, color="#0072B2", lw=2.2, ls=(0, (4, 2)), marker="o", ms=6.5, mfc="white", mew=1.4,
                    label="PPO, unit-direction gradient (v4)", zorder=4)
        ax.axhline(ref8, color="#444444", lw=1.6, ls=(0, (1.5, 2.5)), zorder=2, label="REWIND best-of-8 (no learning)")
        ax.axhline(0, color="#999999", lw=1.0, zorder=1, label="_nolegend_")
        ax.set_title(title, fontsize=16, pad=10, loc="left")
        ax.set_xlabel("Environment steps (millions)")
        ax.set_xlim(0, 1.03); ax.set_ylim(-0.07, 0.36)
        ax.grid(axis="y", color="#e3e3e3", lw=0.9); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Dev utility gain over base, ΔU")
    for ax in axes:                                                  # direction of the metric, as in paper figures
        ax.text(0.012, 0.99, r"$\uparrow$ Higher is better", transform=ax.transAxes, ha="left", va="top",
                fontsize=14.5, color="#222222", fontweight="bold")
    h, lab = axes[1].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=7, frameon=False, fontsize=14, bbox_to_anchor=(0.5, -0.01),
               handlelength=2.6, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=2.5)
    FIG.mkdir(parents=True, exist_ok=True); fig.savefig(FIG / out, bbox_inches="tight", pad_inches=0.12); plt.close(fig)
    print("ref best-of-8 dev", round(ref8, 3))


# ---------------------------------------------------------------- trajectories
def _load():
    from PIL import Image
    c = np.load(C.CACHE / "test.npz")
    bg = np.asarray(Image.open(MAP_IMG).convert("RGB"))
    P = {m: np.load(EVAL / f"pos_{m.replace(':', '_').replace('@', '_at_')}.npy") for m in METHODS}
    Uh = {m: np.load(EVAL / f"{m}.npz")["U_held"] for m in METHODS}
    return c, bg, P, Uh


def _view(c, P, w, aspect=None):
    T = int(c["T"][w]); mem = c["member"][w] > 0.5
    allp = np.concatenate([P[m][w, :T][:, mem] for m in METHODS] + [c["pos_base"][w, 0, :T][:, mem]])
    cen = np.median(allp.reshape(-1, 2), 0)
    span = np.clip(np.percentile(np.abs(allp.reshape(-1, 2) - cen), 97) * 2.4, 1600, 6000)
    half = np.array([span * (aspect or ASPECT), span]) / 2                     # wide panels so the slide shows them larger
    cen = np.clip(cen, half, 15000 - half)                          # keep the view inside the map image
    return T, mem, cen - half, cen + half


def brk(xy, jump=900.0):
    """Path with NaN after a jump larger than `jump` u in one frame (respawn / padding), so no straight line is drawn."""
    xy = np.asarray(xy, np.float64).copy()
    if len(xy) > 1:
        bad = np.linalg.norm(np.diff(xy, axis=0), axis=1) > jump
        xy[1:][bad] = np.nan
    return xy


def _legend_handles(ko=True):
    s = [pe.Stroke(linewidth=4.2, foreground="black", alpha=0.75), pe.Normal()]
    return [Line2D([], [], color=BLUE, lw=2.6, path_effects=s, label="아군 (RL이 고치는 팀)"),
            Line2D([], [], color=RED, lw=2.6, path_effects=s, label="상대"),
            Line2D([], [], color="#bbbbbb", lw=2.0, ls=(0, (2, 1.5)), label="Base 아군 동선 (수정 전)"),
            Line2D([], [], color="#555555", lw=0, marker="s", ms=8, mec="black", label="시작 위치"),
            Line2D([], [], color="#555555", lw=0, marker="o", ms=9, mec="black", label="끝 위치 (첫 사망 시점)")]


def _ulabel(ax, val, fs):
    ax.text(0.03, 0.965, f"U = {val:+.2f}", transform=ax.transAxes, va="top", fontsize=fs, color="white",
            fontproperties=fm.FontProperties(fname=KO_B, size=fs), bbox=dict(facecolor="black", alpha=0.6, lw=0, pad=3))


def traj(wins, out="traj_examples.png"):
    c, bg, P, Uh = _load()
    plt.rcParams["font.family"] = fm.FontProperties(fname=KO).get_name()
    stroke = [pe.Stroke(linewidth=3.2, foreground="black", alpha=0.75), pe.Normal()]
    fig, axes = plt.subplots(len(wins), len(METHODS), figsize=(16, 2.2 * len(wins) + 1.25), dpi=170, squeeze=False)
    for r, w in enumerate(wins):
        T, mem, lo, hi = _view(c, P, w, aspect=2.0)
        team = c["team10"][w]
        for k, m in enumerate(METHODS):
            ax = axes[r, k]
            ax.imshow(bg, extent=[0, 15000, 0, 15000], origin="upper", interpolation="lanczos")
            p = P[m][w]; base = c["pos_base"][w, 0]
            for u in range(10):
                col = BLUE if team[u] == 100 else RED
                a = 1.0 if mem[u] else 0.35
                if team[u] == 100 and m != "base":
                    ax.plot(*brk(base[:T, u]).T, color="white", lw=1.2, ls=(0, (2, 2)), alpha=0.8 * a)
                ax.plot(*brk(p[:T, u]).T, color=col, lw=2.0, alpha=a, path_effects=stroke if mem[u] else None)
                ax.plot(p[T - 1, u, 0], p[T - 1, u, 1], "o", color=col, ms=6, mec="black", mew=0.8, alpha=a)
                ax.plot(p[0, u, 0], p[0, u, 1], "s", color=col, ms=4.5, mec="black", mew=0.6, alpha=a)
            ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_xticks([]); ax.set_yticks([])
            _ulabel(ax, Uh[m][w], 16)
            if r == 0:
                ax.set_title(LABELS[k], fontproperties=fm.FontProperties(fname=KO_B, size=23), pad=9)
            if k == 0:
                ax.set_ylabel(ROWS[r], fontproperties=fm.FontProperties(fname=KO_B, size=18), labelpad=8)
    fig.legend(handles=_legend_handles(), loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.0),
               prop=fm.FontProperties(fname=KO, size=18), handlelength=2.4, columnspacing=2.0)
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=0.5, w_pad=0.4)
    FIG.mkdir(parents=True, exist_ok=True); fig.savefig(FIG / out); plt.close(fig)


def _crop(bg, lo, hi, pad=200):
    """Map image cropped to the view (with a margin) and its extent, so each animation frame redraws a small image."""
    n = bg.shape[0]; s = n / 15000.0
    x0, x1 = int(max(0, (lo[0] - pad) * s)), int(min(n, (hi[0] + pad) * s))
    r0, r1 = int(max(0, n - (hi[1] + pad) * s)), int(min(n, n - (lo[1] - pad) * s))   # row 0 = game z 15000
    return bg[r0:r1, x0:x1], [x0 / s, x1 / s, (n - r1) / s, (n - r0) / s]


def gif(wins, prefix="traj_anim", fps=10, step=1):
    """One GIF per teamfight: four methods side by side, trails grow frame by frame (1 frame = 0.128 s in game)."""
    from matplotlib.animation import FuncAnimation, PillowWriter
    c, bg, P, Uh = _load()
    plt.rcParams["font.family"] = fm.FontProperties(fname=KO).get_name()
    stroke = [pe.Stroke(linewidth=3.4, foreground="black", alpha=0.75), pe.Normal()]
    for n, w in enumerate(wins, 1):
        T, mem, lo, hi = _view(c, P, w)
        team = c["team10"][w]; base = c["pos_base"][w, 0]
        fig, axes = plt.subplots(1, 4, figsize=(16, 4.6), dpi=100)
        trails, heads, btrails = {}, {}, {}
        for k, m in enumerate(METHODS):
            ax = axes[k]
            sub, ext = _crop(bg, lo, hi)
            ax.imshow(sub, extent=ext, origin="upper", interpolation="antialiased")
            ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(LABELS[k], fontproperties=fm.FontProperties(fname=KO_B, size=20), pad=7)
            _ulabel(ax, Uh[m][w], 14)
            for u in range(10):
                col = BLUE if team[u] == 100 else RED
                a = 1.0 if mem[u] else 0.35
                if team[u] == 100 and m != "base":
                    btrails[k, u], = ax.plot([], [], color="white", lw=1.3, ls=(0, (2, 2)), alpha=0.85 * a)
                trails[k, u], = ax.plot([], [], color=col, lw=2.2, alpha=a, path_effects=stroke if mem[u] else None)
                heads[k, u], = ax.plot([], [], "o", color=col, ms=9, mec="black", mew=1.0, alpha=a)
        clock = fig.text(0.5, 0.115, "", ha="center", fontproperties=fm.FontProperties(fname=KO_B, size=15))
        fig.legend(handles=_legend_handles()[:3] + [Line2D([], [], color="#555555", lw=0, marker="o", ms=10, mec="black",
                                                           label="현재 위치")],
                   loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0),
                   prop=fm.FontProperties(fname=KO, size=15), handlelength=2.4, columnspacing=2.0)
        fig.tight_layout(rect=(0, 0.16, 1, 1), w_pad=0.6)
        frames = list(range(1, T + 1, step)) + [T] * int(fps * 1.5)      # hold the last frame 1.5 s

        def draw(t):
            for k, m in enumerate(METHODS):
                p = P[m][w]
                for u in range(10):
                    trails[k, u].set_data(*brk(p[:t, u]).T)
                    heads[k, u].set_data([p[t - 1, u, 0]], [p[t - 1, u, 1]])
                    if (k, u) in btrails:
                        btrails[k, u].set_data(*brk(base[:t, u]).T)
            clock.set_text(f"교전 시작 후 {t * FRAME_S:4.1f}초" + ("  (첫 사망)" if t == T else ""))
            return []

        FIG.mkdir(parents=True, exist_ok=True)
        FuncAnimation(fig, draw, frames=frames, blit=False).save(FIG / f"{prefix}_{n}.gif", writer=PillowWriter(fps=fps))
        plt.close(fig)
        print(f"{prefix}_{n}.gif window {w} T={T} size {os.path.getsize(FIG / f'{prefix}_{n}.gif') / 1e6:.1f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["curves", "traj", "gif"])
    ap.add_argument("--wins", nargs="*", type=int)
    a = ap.parse_args()
    if a.cmd == "curves":
        curves()
    elif a.cmd == "traj":
        traj(a.wins)
    else:
        gif(a.wins)
