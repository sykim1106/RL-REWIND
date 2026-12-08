"""Build the RL episode cache: per window, K base trajectories from the REWIND-lineage diffusion generator (v3_all_s42,
causal, DDIM 50) plus everything the batched TFGN scorer needs (last-32-frame observed tensor, roster slots, GT alive).

usage: python build_cache.py --set {pool,dev,test} --n N --K K --out cache/<name>.npz [--gpu 0]
  pool/dev = val split death windows (seed 0 permutation; dev = the next N after pool), test = test_holdout_2000_death order.
  test2 = the next 500 fights of the same test list (cache/test2.npz): the first test set was looked at while the design
  was revised (v2 to v4), so final numbers are reported on test2.
  dev2 = val split death windows from the 148 matches that are not in the training pool (the dev set in use
  since 2026-12-08, cache/dev_clean.npz; the first dev set shared matches with the training pool).
Writes only under workspace/cache.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import common as C
import anchor_common as AC
from tgl.data.dataset import WindowDataset, make_loader
from tgl.data.champ_speed import q99_for
from tgl.model.generator import Generator, GenConfig
from tgl.model import metrics as M
from tgl.model.train import to_dev


def pick_fids(which, n, pool_n=2400):
    if which in ("test", "test2"):
        d = json.load(open(C.KG / "subsets_v3" / "test_holdout_2000_death.json"))
        if which == "test2":                  # final test (2026-12-08): the fights after the first 500, never looked at during development
            return d["fids"][500:500 + n], "test"
        return d["fids"][:n], "test"
    dirs = AC.G32H_DIRS["val"]
    names = set()
    for d in dirs:
        names |= {p.stem for p in Path(d).glob("*.npz")}
    win = {p.stem for p in (C.DATA / "windows" / "val").glob("*.npz")}
    cand = sorted(names & win)
    rng = np.random.default_rng(0)
    perm = [cand[i] for i in rng.permutation(len(cand))]
    if which == "pool":
        return perm[:n], "val"
    if which == "dev2":                       # match-disjoint dev (2026-12-08): no match of the training pool.
        # 148 such matches exist among the candidates: one fight per match first, then their other fights up to n.
        used = {f.rsplit("_", 1)[0] for f in np.load(C.CACHE / "pool_all.npz")["fid"].tolist()}
        free = [f for f in perm if f.rsplit("_", 1)[0] not in used]
        first, rest, seen = [], [], set()
        for f in free:
            m = f.rsplit("_", 1)[0]
            (rest if m in seen else first).append(f); seen.add(m)
        return (first + rest)[:n], "val"
    if which == "pool2":                      # disjoint from pool (first 2,400) and dev (next 200)
        return perm[pool_n + 200:pool_n + 200 + n], "val"
    return perm[pool_n:pool_n + n], "val"


def pad(a, n, axis, val=0):
    s = list(a.shape); s[axis] = n - a.shape[axis]
    return np.concatenate([a, np.full(s, val, a.dtype)], axis)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["pool", "dev", "test", "pool2", "dev2", "test2"])
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = torch.device("cuda:0")
    fids, split = pick_fids(a.set, a.n * 2)          # oversample: skip windows that fail checks
    cfg = GenConfig.from_json(str(C.GEN_RUN / "cfg.json"))
    ck = torch.load(C.GEN_RUN / "best_ema.pt", map_location=dev, weights_only=True)
    model = Generator(cfg).to(dev).eval(); model.load_state_dict(ck["ema"]); model.sched.to(dev); model.amp = True
    ds = WindowDataset(split, coord=cfg.coord, win_root=str(C.DATA / "windows"), stats_path=str(C.DATA / "meta" / "stats.json"),
                       b2=True, mobx_table=cfg.mobx_table)
    st_speed = json.load(open(C.DATA / "meta" / "champ_speed.json"))
    keep, recs = [], []
    for f in fids:
        if len(keep) >= a.n:
            break
        try:
            r = AC.load_rec(f, split)
        except Exception as e:  # noqa: BLE001
            continue
        if r["is_no_death"] or r["T"] < C.TW + 3:
            continue
        keep.append(f); recs.append(r)
    print(f"{a.set}: {len(keep)} windows", flush=True)
    ds.files = [C.DATA / "windows" / split / f"{f}.npz" for f in keep]
    out = {k: [] for k in ["pos_base", "hp_base", "gt_pos", "T", "alive_b", "valid", "obs_ratio", "X32", "unit_idx", "node_mask",
                           "team_n", "champ_n", "team10", "r10", "champ10", "q99", "member", "role", "fill_pos", "fill_mask"]}
    gen = torch.Generator().manual_seed(a.seed)
    t_start = time.time()
    i0 = 0
    for b in make_loader(ds, a.bs, False, 2):
        b = to_dev(b, dev)
        with torch.no_grad():
            x = model.sample(b, a.K, generator=gen, chunk=128)
        pos, hp = M.to_abs(x, b, cfg.coord, cfg.s_pos)
        B = pos.shape[0]
        for j in range(B):
            r = recs[i0 + j]; assert b["fid"][j] == r["fid"]
            w = np.load(ds.files[i0 + j])
            T = r["T"]; N = len(r["unit_idx"])
            al_full = np.asarray(w["alive"], np.float32); nxt = np.concatenate([al_full[1:], al_full[-1:]], 0)
            alive_b = al_full * nxt                                    # builder convention, all 80 frames
            gt = np.asarray(w["fut_pos"], np.float32).copy(); gt[:T] = r["obs_pos"]
            ratio = np.zeros((80, 10), np.float32); ratio[:T] = r["obs_ratio"]
            X32 = r["X_obs"][T - C.TW:T]                                # [32,N,28]
            fp = np.zeros((C.TW, 10, 2), np.float32); fm = np.zeros((C.TW, 10), np.float32)
            dead = r["alive_b"][T - C.TW:T][:, r["unit_idx"]] < 0.5      # [32,N]
            tt, nn = np.nonzero(dead)
            fp[tt, r["unit_idx"][nn]] = X32[tt, nn, 0:2]; fm[tt, r["unit_idx"][nn]] = 1
            out["pos_base"].append(pos[j].float().cpu().numpy().astype(np.float32))
            out["hp_base"].append(hp[j].float().cpu().numpy().astype(np.float16))
            out["gt_pos"].append(gt); out["T"].append(T); out["alive_b"].append(alive_b)
            out["valid"].append(np.asarray(w["valid"], np.float32)); out["obs_ratio"].append(ratio)
            out["X32"].append(pad(X32, 10, 1)); out["unit_idx"].append(pad(r["unit_idx"], 10, 0))
            out["node_mask"].append(pad(np.ones(N, np.float32), 10, 0)); out["team_n"].append(pad(r["team_n"], 10, 0, 100))
            out["champ_n"].append(pad(r["champ_n"], 10, 0)); out["team10"].append(r["team10"]); out["r10"].append(r["r10"].astype(np.float32))
            out["champ10"].append(r["champ10"]); out["q99"].append(q99_for(r["champ10"][None], st_speed)[0])
            out["member"].append(np.asarray(w["member"], np.float32)); out["role"].append(np.asarray(w["role"], np.int64))
            out["fill_pos"].append(fp); out["fill_mask"].append(fm)
        i0 += B
        if (i0 // a.bs) % 25 == 0:
            el = time.time() - t_start
            print(f"{i0}/{len(keep)} {el:.0f}s eta {el / i0 * (len(keep) - i0):.0f}s", flush=True)
    arr = {k: np.stack(v) for k, v in out.items()}
    arr["fid"] = np.array(keep); arr["split"] = np.array(split)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **arr)
    print("saved", a.out, {k: v.shape for k, v in arr.items()}, f"{time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
