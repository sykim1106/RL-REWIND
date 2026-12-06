"""Test evaluation of RL-REWIND (docs/02_spec/spec.md section 5, docs/03_plan/plan.md E2-E6).

usage: python evaluate.py --runs e1_ppo e1_sac ... --out ../runs/eval/test_main.json [--react N] [--meters]
Per method it stores per-window arrays (npz) + summary with bootstrap CIs.
Scores: U_rew (reward seeds 42,1; fp32, no TTA), U_held (seed 2, mirror TTA), U_indep (XGBoost, no HP/champion).
All U are relative to the observed play (GT) of the same window: U = (R_opp - R_opp^GT) - (R_ally - R_ally^GT).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import common as C
from env import Engine, EnvCfg, INSTR_NAMES, SIDE, INST_SCALE
from scorer import Scorer

ALGOS = {}


def load_model(name):
    from stable_baselines3 import A2C, DDPG, PPO, SAC, TD3
    run = json.load(open(C.RUNS / name / "run.json"))
    cls = dict(ppo=PPO, a2c=A2C, sac=SAC, td3=TD3, ddpg=DDPG)[run["algo"]]
    f = C.RUNS / name / "model_best.zip"
    return cls.load(str(f), device="cuda"), run


class Evaluator:
    def __init__(self, cache, device="cuda:0"):
        self.S = Scorer(device)
        self.cache = cache
        self.E = None
        self.dev = torch.device(device)
        self.c = dict(np.load(cache))
        self.W, self.K = self.c["pos_base"].shape[:2]
        self.wid = np.arange(self.W)
        self.engines = {}
        E = self.engine(EnvCfg(opp_rand=False, instr="none"))
        B = E.B
        wid = torch.arange(self.W, device=self.dev)
        self.side = torch.full((self.W,), SIDE, device=self.dev)
        self.gt = self.risks(E.gt)
        self.sdf = E.sdf

    def engine(self, cfg, n=None):
        key = (tuple(sorted(cfg.__dict__.items())), n)
        if key not in self.engines:
            self.engines[key] = Engine(self.cache, n or self.W, cfg, scorer=self.S, fixed_order=True)
        return self.engines[key]

    @torch.no_grad()
    def risks(self, pos):
        """pos [W,80,10,2] -> dict of per-window team risks: rew (mean of seeds 42,1), held (seed 2, TTA)."""
        E = next(iter(self.engines.values()))
        wid = torch.arange(self.W, device=self.dev)
        X = self.S.build_X(E.B, wid, pos)
        pr = self.S.probs(E.B, wid, X, seeds=(42, 1), tta=False)
        ph = self.S.probs(E.B, wid, X, seeds=(2,), tta=True)
        ra_r, ro_r = self.S.team_risk(pr, E.B.team_n, E.B.node_mask, self.side)
        ra_h, ro_h = self.S.team_risk(ph, E.B.team_n, E.B.node_mask, self.side)
        out = {"ra_rew": ra_r.mean(0), "ro_rew": ro_r.mean(0), "ra_held": ra_h[0], "ro_held": ro_h[0], "X": X}
        return out

    def indep(self, X):
        import anchor_common as AC
        if not hasattr(self, "_ind"):
            self._ind = AC.Indep()
        E = next(iter(self.engines.values()))
        nm = E.B.node_mask.cpu().numpy(); tn = E.B.team_n.cpu().numpy()
        Xn = X.cpu().numpy()
        ra, ro = np.zeros(self.W), np.zeros(self.W)
        for i in range(self.W):
            N = int(nm[i].sum())
            p = self._ind.probs(Xn[i:i + 1, :, :N], tn[i, :N])[0]
            a = tn[i, :N] == SIDE
            ra[i], ro[i] = p[a].sum(), p[~a].sum()
        return ra, ro

    def summarize(self, pos, extra=None, indep=True):
        r = self.risks(pos)
        g = self.gt
        out = {
            "U_rew": ((r["ro_rew"] - g["ro_rew"]) - (r["ra_rew"] - g["ra_rew"])).cpu().numpy(),
            "U_held": ((r["ro_held"] - g["ro_held"]) - (r["ra_held"] - g["ra_held"])).cpu().numpy(),
            "dRa_held": (r["ra_held"] - g["ra_held"]).cpu().numpy(), "dRo_held": (r["ro_held"] - g["ro_held"]).cpu().numpy(),
        }
        if indep:
            if not hasattr(self, "_gt_ind"):
                self._gt_ind = self.indep(g["X"])
            ra, ro = self.indep(r["X"])
            out["U_indep"] = (ro - self._gt_ind[1]) - (ra - self._gt_ind[0])
        out.update(self.physics(pos))
        if extra:
            out.update(extra)
        return out

    @torch.no_grad()
    def physics(self, pos):
        E = next(iter(self.engines.values()))
        T = E.B.T
        f = torch.arange(C.FRAMES, device=self.dev)
        m = (f[None] < T[:, None]).float()[..., None] * E.alive * E.valid * (E.B.team10 == SIDE).float()[:, None]
        s, _ = self.sdf.query(pos)
        inwall = ((s < 0).float() * m).sum((1, 2)) / m.sum((1, 2)).clamp(min=1)
        sp = (pos[:, 1:] - pos[:, :-1]).norm(dim=-1)
        m2 = m[:, 1:] * m[:, :-1]
        over = ((sp > E.q99[:, None]).float() * m2).sum((1, 2)) / m2.sum((1, 2)).clamp(min=1)
        base0 = E.base[:, 0]
        offs = ((pos - base0).norm(dim=-1) * m).sum((1, 2)) / m.sum((1, 2)).clamp(min=1)
        return {"inwall": inwall.cpu().numpy(), "overspeed": over.cpu().numpy(), "offset_u": offs.cpu().numpy()}

    # --------------------------------------------------------------- methods
    @torch.no_grad()
    def rollout(self, act_fn, k=0, instr=0, cfg=None, ko=None):
        cfg = cfg or EnvCfg(opp_rand=False, instr="none")
        E = self.engine(cfg)
        kk = np.full(self.W, k) if np.isscalar(k) else np.asarray(k)
        ko = kk if ko is None else (np.full(self.W, ko) if np.isscalar(ko) else np.asarray(ko))
        E.reset_explicit(self.wid, kk, ko, np.full(self.W, instr))
        live = torch.ones(self.W, dtype=torch.bool, device=self.dev)
        final = E.pos_cur.clone()
        cost = E.c0.clone(); c0 = E.c0.clone()
        for _ in range(C.NSTEP):
            a = act_fn(E).reshape(self.W, 5, 2) * live[:, None, None]
            _, done, info, pos = E.step(a)
            final[live] = pos[live]; cost[live] = info["cost"][live]
            live &= ~done
            if not live.any():
                break
        sc = torch.tensor([1.0] + [INST_SCALE[n] for n in INSTR_NAMES[1:]], device=self.dev)[E.instr]
        return final, ((cost - c0) / torch.maximum(c0, sc)).cpu().numpy()      # normalised cost change (<0 = complies more)

    def policy_fn(self, model):
        def f(E):
            a, _ = model.predict(E.obs().cpu().numpy(), deterministic=True)
            return torch.as_tensor(a, dtype=torch.float32, device=self.dev)
        return f

    def zero_fn(self, E):
        return torch.zeros(self.W, 10, device=self.dev)

    def greedy_fn(self, E):
        """Heuristic: step along d(Phi)/d(action) (reward seed 42), the most sensitive ally takes a full step."""
        g, _ = E.action_grad(torch.arange(E.n, device=self.dev))
        return (g / g.abs().amax((1, 2), keepdim=True).clamp(min=1e-9)).reshape(E.n, 10)

    def random_fn(self, E):
        return torch.rand(self.W, 10, device=self.dev, generator=self._g) * 2 - 1

    @torch.no_grad()
    def select(self, pos_list):
        """pos_list: list of [W,80,10,2] candidates -> best by reward seeds (REWIND rule), per window."""
        E = next(iter(self.engines.values()))
        wid = torch.arange(self.W, device=self.dev)
        U = []
        for p in pos_list:
            X = self.S.build_X(E.B, wid, p)
            pr = self.S.probs(E.B, wid, X, seeds=(42, 1))
            ra, ro = self.S.team_risk(pr, E.B.team_n, E.B.node_mask, self.side)
            U.append((ro - ra).mean(0))
        U = torch.stack(U)                      # [K,W]
        best = U.argmax(0)
        P = torch.stack(pos_list)               # [K,W,80,10,2]
        return P[best, torch.arange(self.W, device=self.dev)], best.cpu().numpy()

    @torch.no_grad()
    def cem(self, k=0, pop=64, iters=4, elite=8, chunk=25, cfg=None, seed=0):
        """Open-loop CEM over the 8x10 action sequence per window, reward model = reward seeds (same as RL)."""
        cfg = cfg or EnvCfg(opp_rand=False, instr="none")
        n = chunk * pop
        E = self.engine(cfg, n)
        g = torch.Generator(device=self.dev).manual_seed(seed)
        out = torch.zeros(self.W, C.FRAMES, 10, 2, device=self.dev)
        evals = 0
        for s in range(0, self.W, chunk):
            w = np.arange(s, min(s + chunk, self.W)); nb = len(w)
            mu = torch.zeros(nb, C.NSTEP, 10, device=self.dev); sd = torch.ones_like(mu) * 0.6
            best_ret = torch.full((nb,), -1e9, device=self.dev); best_pos = None
            for it in range(iters):
                A = (mu[:, None] + sd[:, None] * torch.randn(nb, pop, C.NSTEP, 10, device=self.dev, generator=g)).clamp(-1, 1)
                if it == 0:
                    A[:, 0] = 0                                                     # include the base candidate
                wid = np.repeat(w, pop); wid = np.concatenate([wid, np.full(n - len(wid), w[0])])
                E.reset_explicit(wid, np.full(n, k), np.full(n, k), np.zeros(n))
                ret = torch.zeros(n, device=self.dev); live = torch.ones(n, dtype=torch.bool, device=self.dev)
                Af = torch.zeros(n, C.NSTEP, 10, device=self.dev); Af[:nb * pop] = A.reshape(nb * pop, C.NSTEP, 10)
                final = E.pos_cur.clone()
                for j in range(C.NSTEP):
                    r, done, info, pos = E.step(Af[:, j].reshape(n, 5, 2) * live[:, None, None])
                    ret += r * live; final[live] = pos[live]; live &= ~done
                evals += nb * pop
                R = ret[:nb * pop].reshape(nb, pop)
                top = R.topk(elite, 1).indices
                el = torch.gather(A, 1, top[..., None, None].expand(-1, -1, C.NSTEP, 10))
                mu, sd = el.mean(1), el.std(1).clamp(min=0.05)
                bi = R.argmax(1)
                fr = final[:nb * pop].reshape(nb, pop, C.FRAMES, 10, 2)[torch.arange(nb), bi]
                imp = R.max(1).values > best_ret
                best_ret = torch.where(imp, R.max(1).values, best_ret)
                best_pos = fr if best_pos is None else torch.where(imp[:, None, None, None], fr, best_pos)
            out[w] = best_pos
        return out, evals / self.W


def boot(x, n=2000, seed=0):
    x = np.asarray(x, np.float64); x = x[np.isfinite(x)]
    if len(x) == 0:
        return [float("nan")] * 3
    rng = np.random.default_rng(seed)
    m = rng.choice(x, (n, len(x))).mean(1)
    return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--select-runs", nargs="*", default=[], help="runs also evaluated as RL+best-of-8")
    ap.add_argument("--baselines", action="store_true")
    ap.add_argument("--cem", action="store_true")
    ap.add_argument("--ally-only", action="store_true")
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--greedy-select", action="store_true")
    ap.add_argument("--instr", action="store_true", help="also evaluate each instruction for --runs")
    ap.add_argument("--cache", default=str(C.CACHE / "test.npz"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out_dir = Path(a.out); out_dir.mkdir(parents=True, exist_ok=True)
    ev = Evaluator(a.cache)
    ev._g = torch.Generator(device=ev.dev).manual_seed(0)
    sp = out_dir / "summary.json"
    res = json.load(open(sp)) if sp.exists() else {}     # merge with earlier runs into the same folder

    def save(name, d, t0, pos=None):
        d["sec_per_window"] = (time.time() - t0) / ev.W
        if pos is not None:
            np.save(out_dir / f"pos_{name.replace(':', '_').replace('@', '_at_')}.npy", pos.cpu().numpy().astype(np.float32))
        np.savez(out_dir / f"{name}.npz", **{k: np.asarray(v) for k, v in d.items() if not isinstance(v, (float, int))})
        res[name] = {k: boot(v) for k, v in d.items() if isinstance(v, np.ndarray) and v.ndim == 1 and v.dtype != np.int64}
        res[name]["sec_per_window"] = d["sec_per_window"]
        print(name, {k: round(v[0], 4) for k, v in res[name].items() if isinstance(v, list)}, flush=True)
        json.dump(res, open(out_dir / "summary.json", "w"), indent=1)

    if a.baselines:
        t = time.time(); save("gt", ev.summarize(ev.engines[next(iter(ev.engines))].gt), t, ev.engines[next(iter(ev.engines))].gt)
        t = time.time(); p, _ = ev.rollout(ev.zero_fn, 0); save("base", ev.summarize(p), t, p)
        t = time.time(); p, _ = ev.rollout(ev.random_fn, 0); save("random", ev.summarize(p), t, p)
        for K in (8, 32):
            t = time.time()
            E0 = next(iter(ev.engines.values()))
            sel, best = ev.select([E0.base[:, k] for k in range(min(K, ev.K))])
            save(f"best_of_{K}", ev.summarize(sel, {"choice": best}), t, sel)
    if a.ally_only:      # REWIND selection restricted to the coached team: ally from candidate k, opponent = candidate 0
        for K in (8, 32):
            t = time.time()
            cands = [ev.rollout(ev.zero_fn, k, 0, None, ko=0)[0] for k in range(min(K, ev.K))]
            sel, best = ev.select(cands)
            save(f"best_of_{K}_ally", ev.summarize(sel, {"choice": best}), t, sel)
    if a.greedy:
        t = time.time(); p, _ = ev.rollout(ev.greedy_fn, 0); save("grad_greedy", ev.summarize(p), t, p)
    if a.greedy_select:
        t = time.time()
        cands = [ev.rollout(ev.greedy_fn, k)[0] for k in range(min(8, ev.K))]
        sel, best = ev.select(cands)
        save("grad_greedy+select8", ev.summarize(sel, {"choice": best}), t, sel)
    if a.cem:
        t = time.time(); p, n_eval = ev.cem(); d = ev.summarize(p); d["evals_per_window"] = n_eval; save("cem", d, t, p)
    for name in a.runs:
        model, run = load_model(name)
        from train import parse_cfg  # noqa
        rc = {k: (tuple(v) if isinstance(v, list) else v) for k, v in run["cfg"].items()}
        cfg = EnvCfg(**{**rc, "opp_rand": False, "instr": "none"})
        t = time.time(); p, _ = ev.rollout(ev.policy_fn(model), 0, 0, cfg); save(f"rl:{name}", ev.summarize(p), t, p)
        if a.instr:
            for i, iname in enumerate(INSTR_NAMES[1:], 1):
                c2 = EnvCfg(**{**cfg.__dict__, "instr": iname})
                t = time.time(); p, cr = ev.rollout(ev.policy_fn(model), 0, i, c2)
                d = ev.summarize(p, {"cost_ratio": cr}, indep=False)
                save(f"rl:{name}@{iname}", d, t, p)
        if name in a.select_runs:
            t = time.time()
            cands = [ev.rollout(ev.policy_fn(model), k, 0, cfg)[0] for k in range(min(8, ev.K))]
            sel, best = ev.select(cands)
            save(f"rl+select8:{name}", ev.summarize(sel, {"choice": best}), t, sel)
    print("done", flush=True)


if __name__ == "__main__":
    main()
