"""Opponent re-generation (time-causal generator) and independent instruction meters for given ally trajectories.

usage: python react.py --eval-dir ../runs/eval/test_main --methods base best_of_8 rl:e1_ppo ... --n 300 --K 8
  Each method needs <eval-dir>/pos_<tag>.npy [W,80,10,2] (written by evaluate.py / save_pos below).
  For each window and method: allies fixed to the method's trajectory, opponents re-drawn K times by the generator
  (RePaint observed = blue). U_held (seed 2, TTA) per reaction, success = share of reactions with U_held >= 0.
  --meters: instruction compliance by the independent hand-written meters (rigor/lang_meters.py), stacked per method.
"""
import argparse
import sys
import json
from pathlib import Path

import numpy as np
import torch

import common as C
from scorer import Scorer, Batch
from env import SIDE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--meters", nargs="*", default=None, help="method tags to measure with the independent meters")
    ap.add_argument("--no-react", action="store_true")
    ap.add_argument("--cache", default=str(C.CACHE / "test.npz"))
    a = ap.parse_args()
    d = Path(a.eval_dir)
    dev = torch.device("cuda:0")
    c = dict(np.load(a.cache))
    W = min(a.n, len(c["fid"]))
    pos = {m: torch.as_tensor(np.load(d / f"pos_{m.replace(':', '_').replace('@', '_at_')}.npy")[:W]) for m in dict.fromkeys(a.methods + (a.meters or []))}
    from tgl.data.dataset import WindowDataset, make_loader
    from tgl.model.generator import Generator, GenConfig
    from tgl.model.train import to_dev
    from tgl.model import metrics as M
    from tgl.guidance import compose as CO
    cfg = GenConfig.from_json(str(C.GEN_RUN / "cfg.json"))
    ds = WindowDataset("test", coord=cfg.coord, win_root=str(C.DATA / "windows"), stats_path=str(C.DATA / "meta" / "stats.json"),
                       b2=True, mobx_table=cfg.mobx_table)
    ds.files = [C.DATA / "windows" / "test" / f"{f}.npz" for f in c["fid"][:W]]
    S = Scorer(str(dev)); B = Batch(c, dev)
    side = torch.full((W,), SIDE, device=dev)
    wid_all = torch.arange(W, device=dev)
    gt = torch.as_tensor(c["gt_pos"][:W]).to(dev)
    Xg = S.build_X(B, wid_all, gt)
    pg = S.probs(B, wid_all, Xg, seeds=(2,), tta=True)
    ga, go = S.team_risk(pg, B.team_n[:W], B.node_mask[:W], side)
    ga, go = ga[0], go[0]
    res = {m: {"U": [], "succ": [], "worst": []} for m in a.methods}
    meters = {}
    model = None
    if not a.no_react:
        ck = torch.load(C.GEN_RUN / "best_ema.pt", map_location=dev, weights_only=True)
        model = Generator(cfg).to(dev).eval(); model.load_state_dict(ck["ema"]); model.sched.to(dev); model.amp = True
    if a.meters is not None:
        sys.path.insert(0, str(C.KG / "rigor")); import lang_meters as LM
    gen = torch.Generator().manual_seed(7)
    i0 = 0
    for b in make_loader(ds, a.bs, False, 2):
        b = to_dev(b, dev)
        nb = b["y"].shape[0]
        w = torch.arange(i0, i0 + nb, device=dev)
        obs = (b["team"] == 0).float()                                         # blue = coached, fixed
        for m in a.methods if not a.no_react else []:
            p = pos[m][i0:i0 + nb].to(dev)
            x = b["y"].clone()
            x[..., :2] = (p - b["origin"][:, None]) / cfg.s_pos * b["loss_mask"][..., None]
            rb = CO.replay_batch(b, x, obs)
            with torch.no_grad():
                s = model.sample(rb, a.K, observed=obs, generator=gen, chunk=64)
            rp, _ = M.to_abs(s, b, cfg.coord, cfg.s_pos)                       # [nb,K,80,10,2]
            blue = (b["team"] == 0)[:, None, None, :, None]
            full = torch.where(blue, p[:, None], rp.float())
            flat = full.reshape(nb * a.K, 80, 10, 2)
            ww = w.repeat_interleave(a.K)
            X = S.build_X(B, ww, flat)
            ph = S.probs(B, ww, X, seeds=(2,), tta=True)
            ra, ro = S.team_risk(ph, B.team_n[ww], B.node_mask[ww], torch.full((len(ww),), SIDE, device=dev))
            U = ((ro[0] - go[ww]) - (ra[0] - ga[ww])).reshape(nb, a.K)
            res[m]["U"].append(U.mean(1).cpu().numpy()); res[m]["succ"].append((U >= 0).float().mean(1).cpu().numpy())
            res[m]["worst"].append(U.min(1).values.cpu().numpy())
        if a.meters is not None:
            mask = b["eval_mask"][:, :, None] * b["alive"] * b["valid"]
            rpos, ral = [], []
            for f in ds.files[i0:i0 + nb]:
                rp_, ra_ = LM.ref_frame(np.load(f)); rpos.append(rp_); ral.append(ra_)
            rpos, ral = torch.as_tensor(np.stack(rpos)).to(dev), torch.as_tensor(np.stack(ral)).to(dev)
            P = torch.stack([pos[m][i0:i0 + nb] for m in a.meters], 1).to(dev)   # [nb,M,80,10,2]
            for name in ("rally", "range", "front", "adc_back"):
                v = LM.measure(name, P, b, mask, rpos, ral)
                meters.setdefault(name, {"comp": [], "app": []})
                meters[name]["comp"].append(v["comp"].cpu().numpy()); meters[name]["app"].append(v["applicable"].cpu().numpy())
        i0 += nb
        if (i0 // a.bs) % 10 == 0:
            print(i0, "/", W, flush=True)
    summ = {}
    for m, r in res.items():
        if r["U"]:
            arr = {k: np.concatenate(v) for k, v in r.items()}
            np.savez(d / f"react_{m.replace(':', '_').replace('@', '_at_')}.npz", **arr)
            rng = np.random.default_rng(0)
            summ[m] = {k: [float(v.mean())] + list(np.percentile(rng.choice(v, (2000, len(v))).mean(1), [2.5, 97.5]).astype(float))
                       for k, v in arr.items()}
            print(m, {k: round(v[0], 4) for k, v in summ[m].items()}, flush=True)
    if meters:
        mt = {}
        for name, v in meters.items():
            comp = np.concatenate(v["comp"]); app = np.concatenate(v["app"]).astype(bool)
            mt[name] = {"n_applicable": int(app.sum()),
                        **{m: float(comp[app, j].mean()) for j, m in enumerate(a.meters)}}
            np.savez(d / f"meters_{name}.npz", comp=comp, app=app, methods=np.array(a.meters))
        summ["meters"] = mt
        print(json.dumps(mt, indent=1))
    out = d / ("react_summary.json" if not a.no_react else "meters_summary.json")
    old = json.load(open(out)) if out.exists() else {}
    old.update(summ)
    json.dump(old, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
