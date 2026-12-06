"""RL-REWIND environment: residual refinement of a diffusion-generated teamfight trajectory.

MDP (docs/02_spec/spec.md):
  episode   = one teamfight window + one base candidate from the diffusion generator (REWIND candidate pool)
  step j    = one 10-frame chunk (1.28 s) of the 80-frame generated span; the agent moves the 5 coached (blue) players
  action    = a in [-1,1]^{5x2}: change of each ally's offset from the base trajectory at the chunk end (x dmax u);
              offsets are clipped to |o| <= omax and linearly interpolated inside the chunk (smooth motion)
  physics   = motion-planner layer: in-wall points are pushed out along the SDF gradient, per-frame speed is capped at
              max(q99_champion, base speed) -> a zero action reproduces the base candidate exactly
  reward    = potential-based shaping  r_j = Phi(s_{j+1}) - Phi(s_j) - trust - instruction
              Phi = R_opp - w R_ally (TFGN expected deaths, reward seeds 42+1, no TTA), instruction term from the
              LLM-compiled cost (lang_v3 cache, claude-opus-5-5) relative to the base cost
  terminated when the chunk end passes the first death (anchor, end of G); truncated never (<= 8 steps)

Two interfaces:
  RefineVecEnv(stable_baselines3 VecEnv)   - n parallel episodes on the GPU (used for training)
  TeamfightRefineEnv(gymnasium.Env)        - single episode wrapper (gym interface, check_env)
"""
from dataclasses import dataclass, field, asdict

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

import common as C
from scorer import Scorer, Batch

INSTR = {  # name -> sentence (cache hash in lang_v3/cache_code)
    "rally": "Group up within 700 units of each other before the fight",
    "range": "Stay outside the enemy's attack range",
    "front": "Keep the tank between our carries and the enemy",
    "adc_back": "keep the ADC behind the frontline and stay out of the river",
}
INSTR_NAMES = ["none"] + list(INSTR)
SIDE = 100
# v2 instruction cost scale = 75th percentile of the base-candidate cost on the dev set (measured 2026-11-30, _c0.py)
INST_SCALE = {"rally": 33.43, "range": 6.99, "front": 14.24, "adc_back": 23.96}
N_PF = 15            # per-player features
N_GLOB = 5 + len(INSTR_NAMES)


@dataclass
class EnvCfg:
    dmax: float = 150.0          # max offset change per chunk (u)
    omax: float = 600.0          # max |offset| (u)
    w_ally: float = 1.0          # utility weight on ally risk
    lam_trust: float = 0.02      # per-step penalty on (|offset|/omax)^2, mean over allies
    lam_inst: float = 0.5        # instruction weight (reward for removing the whole base cost)
    p_instr: float = 0.5         # prob. an episode carries an instruction (train)
    instr: str = "mix"           # "mix" | "none" | one of INSTR (fixed)
    shaped: bool = True          # potential shaping each step; False = all reward at the last step (sparse)
    physics: bool = True         # wall push-out + speed cap; False = penalty only (lam_wall)
    lam_wall: float = 0.0        # used when physics=False: penalty per in-wall ally frame share
    opp_rand: bool = True        # opponent trajectory from a different candidate of the same window
    risk_obs: bool = True        # put per-player risk into the observation
    grad_seeds: tuple = (42,)    # v2: seeds used for the gradient feature (one seed of the reward pair, for speed)
    grad_inst: bool = False      # v2: also the instruction-cost gradient (slow: ~0.5 s per 256 envs; off by default)
    greedy_prior: float = 0.0    # v3: action = clip(a_policy + kappa * g/|g|_max) (gradient step as the residual's prior), kappa
    grad_unit: bool = False      # v4: gradient features as unit direction (max-norm over allies) + log10 magnitude
    grad_obs: bool = False       # v2: add d(Phi)/d(action) and d(instruction cost)/d(action) per ally (20 dims)
    reward_seeds: tuple = (42, 1)
    inst_norm: str = "ratio"     # v1 "ratio": (c - c_prev)/c0 ; v2 "scale": (c - c_prev)/max(c0, s_i), step term clipped to +-1
    rew_scale: float = 1.0       # v2: 10 (expected-death units are ~0.01 per step; SAC/TD3 entropy/noise scale)
    seed: int = 0


class SDFT:
    """Terrain SDF on the GPU: bilinear value and gradient (game units, walkable > 0)."""

    def __init__(self, device):
        z = np.load(C.SDF_PATH)
        s = z["sdf"].astype(np.float32)
        self.cell = float(z["cell"])
        gx, gz = np.gradient(s, self.cell)
        self.g = s.shape[0]
        self.t = torch.from_numpy(np.stack([s, gx, gz])).to(device)[None]      # [1,3,G,G]

    def query(self, pos):
        """pos [...,2] -> (sdf [...], grad [...,2])"""
        sh = pos.shape[:-1]
        xy = pos.reshape(1, 1, -1, 2) / (self.g * self.cell) * 2 - 1
        v = F.grid_sample(self.t, xy.flip(-1), mode="bilinear", align_corners=False)[0, :, 0]   # [3,P]
        return v[0].reshape(sh), v[1:].T.reshape(*sh, 2)


class Engine:
    """Batched episode state on the GPU."""

    def __init__(self, cache_path, n_envs, cfg: EnvCfg, device="cuda:0", scorer=None, fixed_order=False):
        self.cfg, self.n, self.dev = cfg, n_envs, torch.device(device)
        c = dict(np.load(cache_path))
        self.cache = c
        self.B = Batch(c, self.dev)
        self.S = scorer or Scorer(device)
        self.sdf = SDFT(self.dev)
        self.base = torch.as_tensor(c["pos_base"]).to(self.dev)                  # [W,K,80,10,2]
        self.W, self.K = self.base.shape[:2]
        self.gt = torch.as_tensor(c["gt_pos"]).to(self.dev)
        team = torch.as_tensor(c["team10"]).to(self.dev)
        self.ally_u = torch.stack([torch.nonzero(team[i] == SIDE)[:, 0] for i in range(self.W)])   # [W,5]
        self.opp_u = torch.stack([torch.nonzero(team[i] != SIDE)[:, 0] for i in range(self.W)])
        self.q99 = torch.as_tensor(c["q99"]).to(self.dev)
        self.alive = self.B.alive_b; self.valid = self.B.valid
        self.r10 = self.B.r10
        self.member = torch.as_tensor(c["member"]).to(self.dev)
        self.rng = np.random.default_rng(cfg.seed)
        self.fixed_order, self.cursor = fixed_order, 0
        self.lang = self._load_lang()
        # GT-relative baseline risk per window (for reporting U vs observed play)
        with torch.no_grad():
            wid = torch.arange(self.W, device=self.dev)
            Xg = self.S.build_X(self.B, wid, self.gt)
            p = self.S.probs(self.B, wid, Xg, seeds=cfg.reward_seeds)
            self.gt_ra, self.gt_ro = self.S.team_risk(p, self.B.team_n, self.B.node_mask, torch.full((self.W,), SIDE, device=self.dev))
        self.gt_phi = (self.gt_ro - cfg.w_ally * self.gt_ra).mean(0)              # [W]
        self.obs_dim = 10 * N_PF + N_GLOB + (20 if cfg.grad_obs else 0) + (2 if (cfg.grad_obs and cfg.grad_unit) else 0)
        self._alloc()

    # ------------------------------------------------------------------ LLM-compiled instruction costs
    def _load_lang(self):
        import llm_guidance as LGd
        out = {}
        self.lang_meta = {}
        for name, text in INSTR.items():
            with torch.enable_grad():                                        # load_compiled re-validates gradients
                term, code, meta = LGd.load_compiled(text, cache_dir=C.KG / "lang_v3" / "cache_code")
            out[name] = (term.fn, bool(term.wants_ref))
            self.lang_meta[name] = {"text": text, "model": meta.get("model"), "hash": meta.get("hash")}
        return out

    def lang_cost(self, pos, wid, instr):
        """pos [b,80,10,2] -> cost [b] for each env's instruction (0 for none)."""
        cost = torch.zeros(pos.shape[0], device=self.dev)
        for k, name in enumerate(INSTR_NAMES[1:], 1):
            m = instr == k
            if m.any():
                w = wid[m]
                ally = (self.B.team10[w] == SIDE).float()
                alive = self.alive[w] * self.valid[w] * self.member[w][:, None]      # LangTerm: alive = m * member
                hp = self.B.ratio[w]
                fn, wants_ref = self.lang[name]
                kw = {"hp_ref": hp[:, 0]} if wants_ref else {}
                cost[m] = fn(pos[m], ally, alive, hp, True, **kw).float()
        return cost

    # ------------------------------------------------------------------ state
    def _alloc(self):
        n, d = self.n, self.dev
        self.wid = torch.zeros(n, dtype=torch.long, device=d)
        self.k = torch.zeros(n, dtype=torch.long, device=d)
        self.ko = torch.zeros(n, dtype=torch.long, device=d)
        self.instr = torch.zeros(n, dtype=torch.long, device=d)
        self.j = torch.zeros(n, dtype=torch.long, device=d)
        self.bound = torch.zeros(n, C.NSTEP + 1, 5, 2, device=d)    # offsets at chunk boundaries
        self.phi = torch.zeros(n, device=d); self.phi0 = torch.zeros(n, device=d)
        self.c0 = torch.zeros(n, device=d); self.cprev = torch.zeros(n, device=d)
        self.risk_u = torch.zeros(n, 10, device=d)
        self.ep_ret = torch.zeros(n, device=d)

    def base_pos(self, idx):
        """[b,80,10,2] base trajectory: allies from candidate k, opponents from candidate ko."""
        w = self.wid[idx]
        pa = self.base[w, self.k[idx]]
        po = self.base[w, self.ko[idx]]
        opp = (self.B.team10[w] != SIDE)[:, None, :, None]
        return torch.where(opp, po, pa)

    def offsets(self, idx, bd=None, j=None):
        """Per-frame ally offsets [b,80,5,2]: linear inside chunks up to the current boundary, held afterwards."""
        bd = self.bound[idx] if bd is None else bd                   # [b,9,5,2]
        j = self.j[idx] if j is None else j
        f = torch.arange(C.FRAMES, device=self.dev)
        seg = (f // C.CHUNK).clamp(max=C.NSTEP - 1)                  # chunk of each frame
        u = ((f % C.CHUNK) + 1).float() / C.CHUNK
        a, b = bd[:, seg], bd[:, seg + 1]                            # [b,80,5,2]
        off = a + (b - a) * u[None, :, None, None]
        done_chunks = seg[None] < j[:, None]                         # frames of finished chunks
        hold = bd[torch.arange(len(idx), device=self.dev), j]        # offset at current boundary
        return torch.where(done_chunks[..., None, None], off, hold[:, None])

    def refined(self, idx, bd=None, j=None):
        w = self.wid[idx]
        base = self.base_pos(idx)
        off = self.offsets(idx, bd, j)
        au = self.ally_u[w]                                          # [b,5]
        gidx = au[:, None, :, None].expand(-1, C.FRAMES, -1, 2)
        pb = torch.gather(base, 2, gidx)                             # [b,80,5,2]
        pr = pb + off
        if self.cfg.physics:
            pr = self._physics(pr, pb, torch.gather(self.q99[w], 1, au))
        pr = pr.clamp(0.0, 14990.0)
        return base.scatter(2, gidx, pr)

    def _physics(self, pr, pb, q99):
        sb, _ = self.sdf.query(pb)
        for _ in range(2):                                           # push out of walls (only where base was walkable)
            s, g = self.sdf.query(pr)
            bad = (s < 0) & (sb >= 0)
            gn = g / g.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            pr = torch.where(bad[..., None], pr + gn * (-s + 2.0)[..., None], pr)
        cap = torch.maximum(q99[:, None], (pb[:, 1:] - pb[:, :-1]).norm(dim=-1))   # [b,79,5]
        st = pr[:, 1:] - pr[:, :-1]                                  # velocity cap, integrated (vectorised)
        sc = torch.clamp(cap / st.norm(dim=-1).clamp(min=1e-6), max=1.0)
        return torch.cat([pr[:, :1], pr[:, :1] + torch.cumsum(st * sc[..., None], 1)], 1)

    def potential(self, idx, pos):
        w = self.wid[idx]
        X = self.S.build_X(self.B, w, pos)
        with torch.autocast("cuda", dtype=torch.float16):                         # reward path: fp16 (|dp| ~1e-3)
            p = self.S.probs(self.B, w, X, seeds=self.cfg.reward_seeds).float()  # [M,b,10] slot probs
        side = torch.full((len(idx),), SIDE, device=self.dev)
        ra, ro = self.S.team_risk(p, self.B.team_n[w], self.B.node_mask[w], side)
        phi = (ro - self.cfg.w_ally * ra).mean(0)
        pm = p.mean(0)                                                           # slots -> units
        ru = torch.zeros(len(idx), 10, device=self.dev).scatter_add_(1, self.B.unit_idx[w], pm * self.B.node_mask[w].float())
        return phi, ru, ra.mean(0), ro.mean(0)

    def action_grad(self, idx, chunk=int(__import__("os").environ.get("RLR_GRAD_CHUNK", 64))):
        """Micro-batched wrapper (backward through the TFGN is memory hungry on shared GPUs)."""
        outs = [self._action_grad(idx[i:i + chunk]) for i in range(0, len(idx), chunk)]
        return torch.cat([o[0] for o in outs]), torch.cat([o[1] for o in outs])

    def _action_grad(self, idx):
        """v2 observation: gradient of Phi and of the normalised instruction cost w.r.t. this step's action (at a = 0),
        i.e. d/d(delta) with bound[j+1] = bound[j] + dmax*delta. -> (g_phi, g_cost) [b,5,2], scaled to 'change per full action'."""
        b = len(idx); ar = torch.arange(b, device=self.dev)
        j = self.j[idx].clamp(max=C.NSTEP - 1)
        w = self.wid[idx]
        with torch.enable_grad():
            delta = torch.zeros(b, 5, 2, device=self.dev, requires_grad=True)
            bd = self.bound[idx].clone()
            bd2 = bd.clone()
            bd2[ar, j + 1] = bd[ar, j] + self.cfg.dmax * delta
            pos = self.refined(idx, bd2, j + 1)
            X = self.S.build_X(self.B, w, pos)
            with torch.autocast("cuda", dtype=torch.float16):
                p = self.S.probs_g(self.B, w, X, seeds=self.cfg.grad_seeds).float()
            side = torch.full((b,), SIDE, device=self.dev)
            ra, ro = self.S.team_risk(p, self.B.team_n[w], self.B.node_mask[w], side)
            phi = (ro - self.cfg.w_ally * ra).mean(0)
            g_phi, = torch.autograd.grad(phi.sum(), delta, retain_graph=False)
            g_c = torch.zeros_like(g_phi)
            ins = self.instr[idx]
            if self.cfg.grad_inst and (ins > 0).any():
                delta2 = torch.zeros(b, 5, 2, device=self.dev, requires_grad=True)
                bd3 = bd.clone(); bd3[ar, j + 1] = bd[ar, j] + self.cfg.dmax * delta2
                pos2 = self.refined(idx, bd3, j + 1)
                c = self.lang_cost(pos2, w, ins)
                sc = torch.tensor([1.0] + [INST_SCALE[n] for n in INSTR_NAMES[1:]], device=self.dev)[ins]
                cn = self.cfg.lam_inst * c / torch.maximum(self.c0[idx], sc)
                if cn.requires_grad:
                    g_c, = torch.autograd.grad(cn.sum(), delta2, allow_unused=True)
                    g_c = torch.zeros_like(g_phi) if g_c is None else g_c
        return torch.nan_to_num(g_phi).detach(), torch.nan_to_num(g_c).detach()

    # ------------------------------------------------------------------ reset / step
    def reset_idx(self, idx):
        if len(idx) == 0:
            return
        b = len(idx)
        if self.fixed_order:
            w = (self.cursor + np.arange(b)) % self.W; self.cursor += b
            k = np.zeros(b, np.int64)
        else:
            w = self.rng.integers(0, self.W, b); k = self.rng.integers(0, self.K, b)
        ko = (k + self.rng.integers(1, self.K, b)) % self.K if (self.cfg.opp_rand and not self.fixed_order) else k
        if self.cfg.instr == "mix":
            ins = np.where(self.rng.random(b) < self.cfg.p_instr, self.rng.integers(1, len(INSTR_NAMES), b), 0)
        else:
            ins = np.full(b, INSTR_NAMES.index(self.cfg.instr))
        t = lambda a: torch.as_tensor(a, device=self.dev)
        self.wid[idx], self.k[idx], self.ko[idx], self.instr[idx] = t(w), t(k), t(ko), t(ins)
        self._init_state(idx)

    def reset_explicit(self, wid, k, ko, instr):
        """Evaluation: env i <- (window wid[i], ally candidate k[i], opponent candidate ko[i], instruction id)."""
        idx = torch.arange(self.n, device=self.dev)
        t = lambda a: torch.as_tensor(np.asarray(a), device=self.dev, dtype=torch.long)
        self.wid[:], self.k[:], self.ko[:], self.instr[:] = t(wid), t(k), t(ko), t(instr)
        self._init_state(idx)

    def _init_state(self, idx):
        self.j[idx] = 0; self.bound[idx] = 0; self.ep_ret[idx] = 0
        pos = self.refined(idx)
        phi, ru, _, _ = self.potential(idx, pos)
        self.phi[idx], self.phi0[idx], self.risk_u[idx] = phi, phi, ru
        if not hasattr(self, 'pos_cur'):
            self.pos_cur = torch.zeros(self.n, C.FRAMES, 10, 2, device=self.dev)
        self.pos_cur[idx] = pos
        c = self.lang_cost(pos, self.wid[idx], self.instr[idx])
        self.c0[idx], self.cprev[idx] = c, c

    def step(self, act):
        """act [n,5,2] in [-1,1] -> reward [n], done [n], info dict of tensors."""
        cfg, n = self.cfg, self.n
        idx = torch.arange(n, device=self.dev)
        if cfg.greedy_prior > 0 and hasattr(self, "g_last"):
            act = act + cfg.greedy_prior * self.g_last
        act = act.clamp(-1, 1)
        ar = torch.arange(n, device=self.dev)
        cur = self.bound[ar, self.j]
        new = cur + cfg.dmax * act
        nrm = new.norm(dim=-1, keepdim=True)
        new = new * torch.clamp(cfg.omax / nrm.clamp(min=1e-6), max=1.0)
        self.bound[ar, self.j + 1] = new
        self.j += 1
        pos = self.refined(idx)
        phi, ru, ra, ro = self.potential(idx, pos)
        c = self.lang_cost(pos, self.wid, self.instr)
        T = self.B.T[self.wid]
        done = (self.j * C.CHUNK >= T) | (self.j >= C.NSTEP)
        trust = cfg.lam_trust * ((new.norm(dim=-1) / cfg.omax) ** 2).mean(-1)
        has_i = (self.instr > 0).float()
        if cfg.inst_norm == "scale":
            sc = torch.tensor([1.0] + [INST_SCALE[n] for n in INSTR_NAMES[1:]], device=self.dev)[self.instr]
            ci = cfg.lam_inst * has_i * ((c - self.cprev) / torch.maximum(self.c0, sc)).clamp(-1, 1)
        else:
            ci = cfg.lam_inst * has_i * (c - self.cprev) / (self.c0 + 1e-3)
        r_shape = (phi - self.phi) - ci - trust
        if not cfg.physics and cfg.lam_wall > 0:
            w = self.wid; au = self.ally_u[w]
            pa = torch.gather(pos, 2, au[:, None, :, None].expand(-1, C.FRAMES, -1, 2))
            s, _ = self.sdf.query(pa)
            r_shape = r_shape - cfg.lam_wall * (s < 0).float().mean((1, 2))
        r_shape = r_shape * cfg.rew_scale
        if cfg.shaped:
            rew = r_shape
        else:   # sparse: everything at the terminal step (same return)
            self.ep_ret += r_shape
            rew = torch.where(done, self.ep_ret, torch.zeros_like(r_shape))
        info = dict(phi=phi, dU=phi - self.phi0, ra=ra, ro=ro, cost=c, c0=self.c0.clone(),
                    off=new.norm(dim=-1).mean(-1), instr=self.instr.clone(), wid=self.wid.clone(), k=self.k.clone())
        self.phi, self.risk_u, self.cprev = phi, ru, c
        self.pos_cur = pos
        return rew, done, info, pos

    # ------------------------------------------------------------------ observation
    def obs(self, idx=None):
        idx = torch.arange(self.n, device=self.dev) if idx is None else idx
        b = len(idx)
        w = self.wid[idx]
        T = self.B.T[w]
        j = self.j[idx]
        f0 = torch.minimum(j * C.CHUNK, T - 1)
        f1 = torch.minimum((j + 1) * C.CHUNK, T - 1)
        pos = self.pos_cur[idx]
        base = self.base_pos(idx)
        ar = torch.arange(b, device=self.dev)
        order = torch.cat([self.ally_u[w], self.opp_u[w]], 1)                       # [b,10] allies first
        g2 = lambda x: torch.gather(x, 1, order[..., None].expand(-1, -1, x.shape[-1])) if x.ndim == 3 else torch.gather(x, 1, order)
        p_now = g2(pos[ar, f0]); b_now = g2(base[ar, f0]); b_nxt = g2(base[ar, f1])
        alive = g2(self.alive[w, f0]) if False else torch.gather(self.alive[w][ar, f0], 1, order)
        hp = torch.gather(self.B.ratio[w][ar, f0], 1, order)
        cen = (p_now[:, :5] * alive[:, :5, None]).sum(1) / alive[:, :5].sum(1, keepdim=True).clamp(min=1)
        rel = (p_now - cen[:, None]) / 3000.0
        vel = (b_nxt - b_now) / 1000.0
        off = torch.zeros(b, 10, 2, device=self.dev)
        off[:, :5] = self.bound[idx][ar, j] / self.cfg.omax
        s, gr = self.sdf.query(p_now)
        node = torch.zeros(b, 10, device=self.dev).scatter_(1, self.B.unit_idx[w], self.B.node_mask[w].float())
        node = torch.gather(node, 1, order)
        rng = torch.gather(self.r10[w], 1, order) / 1000.0
        q = torch.gather(self.q99[w], 1, order) / 200.0
        risk = torch.gather(self.risk_u[idx], 1, order) * (1.0 if self.cfg.risk_obs else 0.0)
        gn = gr / gr.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        pf = torch.cat([rel, vel, off, (s / 1000.0).clamp(-1, 1)[..., None], gn, hp[..., None], alive[..., None],
                        node[..., None], rng[..., None], q[..., None], risk[..., None]], -1)            # [b,10,15]
        oh = F.one_hot(self.instr[idx], len(INSTR_NAMES)).float()
        cratio = torch.where(self.instr[idx] > 0, self.cprev[idx] / (self.c0[idx] + 1e-3), torch.zeros(b, device=self.dev))
        glob = torch.stack([j.float() / C.NSTEP, (T - f0).float() / 80.0,
                            self.phi[idx] * (1.0 if self.cfg.risk_obs else 0.0),
                            (self.phi[idx] - self.phi0[idx]) * (1.0 if self.cfg.risk_obs else 0.0), cratio.clamp(0, 3)], -1)
        parts = [pf.reshape(b, -1), glob, oh]
        if self.cfg.grad_obs:
            gp, gc = self.action_grad(idx)
            if not hasattr(self, "g_last"):
                self.g_last = torch.zeros(self.n, 5, 2, device=self.dev)
            tot = gp - gc                                                # ascent direction of Phi - instruction cost
            self.g_last[idx] = tot / tot.abs().amax((1, 2), keepdim=True).clamp(min=1e-9)
            if self.cfg.grad_unit:
                mp = gp.abs().amax((1, 2), keepdim=True).clamp(min=1e-9); mc = gc.abs().amax((1, 2), keepdim=True).clamp(min=1e-9)
                parts += [(gp / mp).reshape(b, -1), (gc / mc * (gc.abs().amax((1, 2), keepdim=True) > 1e-9)).reshape(b, -1),
                          ((torch.log10(mp) + 3) / 2).reshape(b, 1), ((torch.log10(mc) + 3) / 2).clamp(-2, 2).reshape(b, 1)]
            else:
                parts += [(gp * 10.0).clamp(-5, 5).reshape(b, -1), (gc * 10.0).clamp(-5, 5).reshape(b, -1)]
        return torch.cat(parts, -1)


class RefineVecEnv(VecEnv):
    """SB3 VecEnv: n episodes advanced together on the GPU, auto-reset on done."""

    def __init__(self, cache_path, n_envs=64, cfg=None, device="cuda:0", scorer=None, fixed_order=False):
        self.E = Engine(cache_path, n_envs, cfg or EnvCfg(), device, scorer, fixed_order)
        obs_space = gym.spaces.Box(-10.0, 10.0, (self.E.obs_dim,), np.float32)
        act_space = gym.spaces.Box(-1.0, 1.0, (10,), np.float32)
        super().__init__(n_envs, obs_space, act_space)
        self._act = None
        self.ep_stats = []

    def reset(self):
        idx = torch.arange(self.num_envs, device=self.E.dev)
        self.ret_acc = torch.zeros(self.num_envs, device=self.E.dev)
        with torch.no_grad():
            self.E.reset_idx(idx)
            return self.E.obs().cpu().numpy().astype(np.float32)

    def step_async(self, actions):
        self._act = actions

    def step_wait(self):
        E = self.E
        with torch.no_grad():
            a = torch.as_tensor(np.asarray(self._act), dtype=torch.float32, device=E.dev).reshape(self.num_envs, 5, 2)
            rew, done, info, _ = E.step(a)
            # Episode return (sum of the rewards the agent received) and length (decision steps), for SB3's
            # rollout/ep_rew_mean, rollout/ep_len_mean and rollout/success_rate (success = Utility above the base candidate).
            if not hasattr(self, "ret_acc"):
                self.ret_acc = torch.zeros(self.num_envs, device=E.dev)
            self.ret_acc += rew
            term_obs = E.obs()
            d = torch.nonzero(done)[:, 0]
            infos = [{} for _ in range(self.num_envs)]
            if len(d):
                to = term_obs[d].cpu().numpy()
                for q, i in enumerate(d.tolist()):
                    dU = float(info["dU"][i])
                    infos[i] = {"terminal_observation": to[q], "TimeLimit.truncated": False,
                                "dU": dU, "off": float(info["off"][i]), "instr": int(info["instr"][i]),
                                "cost_ratio": float(info["cost"][i] / (info["c0"][i] + 1e-3)) if int(info["instr"][i]) > 0 else float("nan"),
                                "episode": {"r": float(self.ret_acc[i]), "l": int(E.j[i]), "t": 0.0},
                                "is_success": dU > 0}
                self.ret_acc[d] = 0
                E.reset_idx(d)
            obs = E.obs().cpu().numpy().astype(np.float32)
        return obs, rew.cpu().numpy().astype(np.float32), done.cpu().numpy(), infos

    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name, None)] * len(self._get_indices(indices))

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *a, indices=None, **k):
        return [None] * len(self._get_indices(indices))

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self._get_indices(indices))

    def seed(self, seed=None):
        self.E.rng = np.random.default_rng(seed); return [seed] * self.num_envs


class TeamfightRefineEnv(gym.Env):
    """Gymnasium single-episode interface over the same engine (n=1)."""
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, cache_path, cfg=None, device="cuda:0", scorer=None, render_mode=None):
        self.E = Engine(cache_path, 1, cfg or EnvCfg(), device, scorer)
        self.observation_space = gym.spaces.Box(-10.0, 10.0, (self.E.obs_dim,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (10,), np.float32)
        self.render_mode = render_mode
        self._pos = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.E.rng = np.random.default_rng(seed)
        with torch.no_grad():
            self.E.reset_idx(torch.zeros(1, dtype=torch.long, device=self.E.dev))
            o = self.E.obs()[0].cpu().numpy().astype(np.float32)
        return o, {"window": str(self.E.cache["fid"][int(self.E.wid[0])]), "instr": INSTR_NAMES[int(self.E.instr[0])]}

    def step(self, action):
        with torch.no_grad():
            a = torch.as_tensor(np.asarray(action), dtype=torch.float32, device=self.E.dev).reshape(1, 5, 2)
            r, done, info, pos = self.E.step(a)
            self._pos = pos[0].cpu().numpy()
            o = self.E.obs()[0].cpu().numpy().astype(np.float32)
        inf = {k: float(v[0]) for k, v in info.items()}
        return o, float(r[0]), bool(done[0]), False, inf

    def render(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(4, 4), dpi=80)
        if self._pos is not None:
            for u in range(10):
                ax.plot(self._pos[:, u, 0], self._pos[:, u, 1], color="tab:blue" if u < 5 else "tab:red")
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        plt.close(fig)
        return img
