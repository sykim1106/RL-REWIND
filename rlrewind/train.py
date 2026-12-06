"""Train one RL agent (SB3) on RefineVecEnv; TensorBoard logs + periodic dev evaluation.

usage: python train.py --algo ppo --name ppo_main --steps 600000 [--cfg key=val ...] [--seed 0]
Outputs under workspace/runs/<name>/: tb/ (TensorBoard), model_best.zip, model_last.zip, dev_log.jsonl, run.json
"""
import argparse
import json
import time
from dataclasses import asdict

import numpy as np
import torch
from stable_baselines3 import A2C, DDPG, PPO, SAC, TD3
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.noise import NormalActionNoise

import common as C
from env import EnvCfg, RefineVecEnv, Engine, INSTR_NAMES, INST_SCALE


def parse_cfg(kvs):
    cfg = EnvCfg()
    for kv in kvs or []:
        k, v = kv.split("=", 1)
        cur = getattr(cfg, k)
        if isinstance(cur, bool):
            v = v.lower() in ("1", "true", "yes")
        elif isinstance(cur, tuple):
            v = tuple(int(x) for x in v.split(","))
        else:
            v = type(cur)(v)
        setattr(cfg, k, v)
    return cfg


def make_model(algo, env, seed, tb, lr=None, gamma=0.99, net=(256, 256)):
    pk = dict(net_arch=list(net))
    if algo == "ppo":
        return PPO("MlpPolicy", env, n_steps=32, batch_size=2048, n_epochs=10, learning_rate=lr or 3e-4, gamma=gamma,
                   gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, policy_kwargs=pk, tensorboard_log=tb, seed=seed, verbose=0,
                   device="cuda")
    if algo == "a2c":
        return A2C("MlpPolicy", env, n_steps=8, learning_rate=lr or 7e-4, gamma=gamma, gae_lambda=0.95, policy_kwargs=pk,
                   tensorboard_log=tb, seed=seed, verbose=0, device="cuda")
    n_act = env.action_space.shape[0]
    noise = NormalActionNoise(np.zeros(n_act), 0.2 * np.ones(n_act))
    common = dict(buffer_size=400_000, batch_size=1024, learning_starts=10_000, gamma=gamma, tau=0.005, train_freq=1,
                  gradient_steps=16, policy_kwargs=pk, tensorboard_log=tb, seed=seed, verbose=0, device="cuda")
    if algo == "sac":
        return SAC("MlpPolicy", env, learning_rate=lr or 3e-4, **common)
    if algo == "td3":
        return TD3("MlpPolicy", env, learning_rate=lr or 3e-4, action_noise=noise, **common)
    if algo == "ddpg":
        return DDPG("MlpPolicy", env, learning_rate=lr or 3e-4, action_noise=noise, **common)
    raise ValueError(algo)


@torch.no_grad()
def rollout(model, engine, instr="none", deterministic=True):
    """Run the policy once over every dev window (candidate 0). -> dict of mean metrics."""
    E = engine
    E.cfg.instr = instr
    E.cursor = 0
    idx = torch.arange(E.n, device=E.dev)
    E.reset_idx(idx)
    alive = torch.ones(E.n, dtype=torch.bool, device=E.dev)
    dU = torch.zeros(E.n, device=E.dev); cr = torch.zeros(E.n, device=E.dev); off = torch.zeros(E.n, device=E.dev)
    ln = torch.zeros(E.n, device=E.dev)
    for _ in range(C.NSTEP):
        o = E.obs().cpu().numpy()
        a, _ = model.predict(o, deterministic=deterministic)
        a = torch.as_tensor(a, dtype=torch.float32, device=E.dev).reshape(E.n, 5, 2) * alive[:, None, None]
        _, done, info, _ = E.step(a)
        upd = alive.clone()
        dU[upd] = info["dU"][upd]; off[upd] = info["off"][upd]; ln[upd] += 1
        sc = torch.tensor([1.0] + [INST_SCALE[n] for n in INSTR_NAMES[1:]], device=E.dev)[E.instr]
        cr[upd] = ((info["cost"] - info["c0"]) / torch.maximum(info["c0"], sc))[upd]     # normalised cost change (<0 = better)
        alive &= ~done
        if not alive.any():
            break
    out = {"dU": float(dU.mean()), "off": float(off.mean()), "success": float((dU > 0).float().mean()), "len": float(ln.mean())}
    if instr != "none":
        out["cost_ratio"] = float(cr.mean())
    return out


class Logger(BaseCallback):
    def __init__(self, dev_engine, out_dir, every=50_000):
        super().__init__()
        self.E, self.out, self.every, self.next = dev_engine, out_dir, every, every
        self.best = -1e9
        self.buf = {"dU": [], "off": [], "cost_ratio": [], "return": [], "len": [], "success": []}

    def _on_step(self):
        for inf in self.locals.get("infos", []):
            if "dU" in inf:
                self.buf["dU"].append(inf["dU"]); self.buf["off"].append(inf["off"])
                if "episode" in inf:
                    self.buf["return"].append(inf["episode"]["r"]); self.buf["len"].append(inf["episode"]["l"])
                    self.buf["success"].append(float(inf["is_success"]))
                if inf["instr"] > 0:
                    self.buf["cost_ratio"].append(inf["cost_ratio"])
        if len(self.buf["dU"]) >= 2000:
            for k, v in self.buf.items():
                if v:
                    self.logger.record(f"episode/{k}", float(np.mean(v)))
            self.buf = {k: [] for k in self.buf}
        if self.num_timesteps >= self.next:
            self.next += self.every
            self.evaluate()
        return True

    def evaluate(self):
        r0 = rollout(self.model, self.E, "none")
        r1 = rollout(self.model, self.E, "rally")
        self.logger.record("dev/dU", r0["dU"]); self.logger.record("dev/offset_u", r0["off"])
        self.logger.record("dev/success", r0["success"]); self.logger.record("dev/ep_len", r0["len"])
        self.logger.record("dev/rally_cost_ratio", r1["cost_ratio"]); self.logger.record("dev/rally_dU", r1["dU"])
        rec = {"t": self.num_timesteps, "wall": time.time(), **{f"none_{k}": v for k, v in r0.items()},
               **{f"rally_{k}": v for k, v in r1.items()}}
        with open(self.out / "dev_log.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        if r0["dU"] > self.best:
            self.best = r0["dU"]
            self.model.save(self.out / "model_best")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=600_000)
    ap.add_argument("--n-envs", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--net", type=int, nargs="+", default=[256, 256])
    ap.add_argument("--cfg", nargs="*")
    ap.add_argument("--pool", default=str(C.CACHE / "pool.npz"))
    ap.add_argument("--dev", default=str(C.CACHE / "dev.npz"))
    ap.add_argument("--eval-every", type=int, default=50_000)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    cfg = parse_cfg(a.cfg); cfg.seed = a.seed
    out = C.RUNS / a.name
    out.mkdir(parents=True, exist_ok=True)
    env = RefineVecEnv(a.pool, a.n_envs, cfg)
    dcfg = EnvCfg(**{**asdict(cfg), "opp_rand": False})
    ndev = int(np.load(a.dev)["T"].shape[0])
    dev_engine = Engine(a.dev, ndev, dcfg, scorer=env.E.S, fixed_order=True)
    run = {"algo": a.algo, "name": a.name, "steps": a.steps, "n_envs": a.n_envs, "seed": a.seed, "lr": a.lr, "gamma": a.gamma, "net": a.net, "cfg": asdict(cfg),
           "pool": a.pool, "dev": a.dev, "n_pool_windows": env.E.W, "K_pool": env.E.K, "lang": env.E.lang_meta,
           "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(run, open(out / "run.json", "w"), indent=1, default=str)
    model = make_model(a.algo, env, a.seed, str(out / "tb"), a.lr, a.gamma, a.net)
    cb = Logger(dev_engine, out, a.eval_every)
    t = time.time()
    model.learn(total_timesteps=a.steps, callback=cb, tb_log_name=a.algo, progress_bar=False,
                log_interval=10 if a.algo == "a2c" else (1 if a.algo == "ppo" else 4))   # A2C default 100 = only 2 TensorBoard dumps in 500k
    cb.evaluate()
    model.save(out / "model_last")
    run.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), train_s=time.time() - t, best_dev_dU=cb.best)
    json.dump(run, open(out / "run.json", "w"), indent=1, default=str)
    print(json.dumps({"name": a.name, "best_dev_dU": cb.best, "train_s": run["train_s"]}))


if __name__ == "__main__":
    main()
