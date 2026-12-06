"""Batched GPU death-risk scorer (TFGN v3_all_g32hstt_h4) for many windows at once.

Same channel contract as tgl.tfgn.rebuild.rebuild_X (hard path) restricted to the last 32 frames of G, which is all the
TFGN reads. Windows with different rosters are padded to 10 slots and masked with node_mask.
Positions/HP/alive/valid convention = anchor_common.rebuild (observed HP ratio x builder alive, observed valid,
dead roster cells take the observed position).

Seeds: the reward uses REWARD_SEEDS (42, 1) without mirror TTA; reports use the held-out seed 2 with mirror TTA
(never used for reward or selection) -> "held-out" utility.
"""
import json

import numpy as np
import torch

import common as C
from tgl.tfgn import rebuild as RB
from tgl.guidance import value as V

SEED_ORDER = (42, 1, 2)
RATIO_MAX = 1.5


class Batch:
    """Static per-window tensors on device, indexed by window id."""

    def __init__(self, cache, device):
        t = lambda k, dt=torch.float32: torch.as_tensor(np.asarray(cache[k])).to(device, dt)
        self.dev = device
        self.T = t("T", torch.long)
        self.alive_b, self.valid, self.ratio = t("alive_b"), t("valid"), t("obs_ratio")
        self.X32, self.unit_idx, self.node_mask = t("X32"), t("unit_idx", torch.long), t("node_mask", torch.bool)
        self.team_n, self.champ_n, self.team10, self.r10 = t("team_n", torch.long), t("champ_n"), t("team10", torch.long), t("r10")
        self.fill_pos, self.fill_mask = t("fill_pos"), t("fill_mask")
        self.n = self.T.shape[0]


class Scorer:
    def __init__(self, device="cuda:0", seeds=SEED_ORDER):
        self.dev = torch.device(device)
        ckpts = [str(C.KG / "judge_v3_full" / "runs_tfgn" / f"{C.JUDGE_NAME}_s{s}.pt") for s in seeds]
        self.rs = V.RiskScorer(ckpts, stats_root=C.KG / "judge_v3" / "tfgn" / "g32h_lkr", device=str(self.dev))
        _ = self.rs.models
        cal = json.load(open(C.JUDGE_CALIB))["platt"]
        self.cal = torch.tensor([cal[str(s)] for s in seeds], dtype=torch.float32, device=self.dev)   # [M,2]
        self.seeds = tuple(seeds)

    # ---------------------------------------------------------------- X rebuild (torch, hard)
    def build_X(self, B: Batch, wid, pos):
        """wid [b] window ids, pos [b,80,10,2] candidate positions (game units, absolute) -> X [b,32,10,28]."""
        T = B.T[wid]
        ar = torch.arange(C.TW, device=self.dev)
        fr = (T[:, None] - C.TW + ar[None]).clamp(min=0)                              # [b,32] frame index of G tail
        g = lambda a: torch.gather(a[wid], 1, fr[:, :, None].expand(-1, -1, a.shape[-1]))  # [b,32,10]
        alive, valid, ratio = g(B.alive_b), g(B.valid), g(B.ratio)
        p = torch.gather(pos, 1, fr[:, :, None, None].expand(-1, -1, 10, 2))            # [b,32,10,2]
        fm = B.fill_mask[wid][..., None]
        p = p * (1 - fm) + B.fill_pos[wid] * fm                                         # dead roster cells -> observed
        ui = B.unit_idx[wid]                                                            # [b,10]
        nm = B.node_mask[wid]
        team10, r10 = B.team10[wid], B.r10[wid]
        same = team10[:, :, None] == team10[:, None, :]                                 # unit x unit
        eye = torch.eye(10, dtype=torch.bool, device=self.dev)[None]
        enemy_u, ally_u = ~same & ~eye, same & ~eye
        thr_u = torch.maximum(r10[:, :, None], r10[:, None, :])
        gi = lambda m: torch.gather(m, 1, ui[:, :, None].expand(-1, -1, 10))            # rows -> slots [b,N,10]
        enemy, ally, thr = gi(enemy_u), gi(ally_u), gi(thr_u)
        P = torch.gather(p, 2, ui[:, None, :, None].expand(-1, C.TW, -1, 2))            # [b,32,N,2]
        d = torch.linalg.norm(P[:, :, :, None, :] - p[:, :, None, :, :], dim=-1)       # [b,32,N,10]
        cand = ((alive > 0) & (valid > 0))[:, :, None, :]
        en, al = cand & enemy[:, None], cand & ally[:, None]

        def near(mask):
            nr = torch.where(mask, d, torch.full_like(d, float("inf"))).amin(-1)
            cnt = ((d <= RB.RADIUS) & mask).sum(-1).float()
            return cnt, torch.where(torch.isfinite(nr), nr, torch.full_like(nr, RB.NO_TARGET_DIST))
        c22, c24 = near(en)
        c23, c25 = near(al)
        c26 = ((d <= thr[:, None]) & en).sum(-1).float()
        c27 = ((d <= RB.RHO_A) & al).sum(-1).float()
        hr = torch.gather((ratio * alive).clamp(0, RATIO_MAX), 2, ui[:, None, :].expand(-1, C.TW, -1))
        Xo = B.X32[wid]
        X = torch.cat([P, hr[..., None], Xo[..., 3:22], torch.stack([c22, c23, c24, c25, c26, c27], -1)], -1)
        vs = torch.gather(valid, 2, ui[:, None, :].expand(-1, C.TW, -1))
        X = X * ((vs > 0) & nm[:, None])[..., None].float()
        return X

    # ---------------------------------------------------------------- risk
    @torch.no_grad()
    def probs(self, B: Batch, wid, X, seeds=(42, 1), tta=False, chunk=128):
        """-> calibrated per-seed death probabilities [len(seeds), b, 10] (padded slots = 0)."""
        return self.probs_g(B, wid, X, seeds, tta, chunk)

    def probs_g(self, B: Batch, wid, X, seeds=(42, 1), tta=False, chunk=128):
        """Same as probs but differentiable (used for the action-gradient observation, v2)."""
        idx = [self.seeds.index(s) for s in seeds]
        outs = []
        for i in range(0, X.shape[0], chunk):
            sl = slice(i, i + chunk)
            w = wid[sl]
            team, champ, nm = B.team_n[w], B.champ_n[w], B.node_mask[w]
            views = [X[sl], V.mirror(X[sl])] if tta else [X[sl]]
            z = 0
            for v in views:
                Xc, tb, tm, nmask = self.rs._prep(v, team, champ, None, nm)
                z = z + torch.stack([self.rs.models[k](Xc, tm, nmask, tb) for k in idx])
            z = z / len(views)
            c = self.cal[idx]
            z = c[:, 0, None, None] * z + c[:, 1, None, None]
            outs.append(torch.sigmoid(z) * nm[None].float())
        return torch.cat(outs, 1)

    @staticmethod
    def team_risk(p, team_n, node_mask, side):
        """p [M,b,10] -> (R_ally, R_opp) [M,b] expected deaths (sum over roster slots)."""
        a = ((team_n == side[:, None]) & node_mask).float()
        o = ((team_n != side[:, None]) & node_mask).float()
        return (p * a[None]).sum(-1), (p * o[None]).sum(-1)
