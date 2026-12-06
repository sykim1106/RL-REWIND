import time, numpy as np, torch, common as C
from env import RefineVecEnv, TeamfightRefineEnv, EnvCfg
from stable_baselines3.common.env_checker import check_env
e = TeamfightRefineEnv(str(C.CACHE/"_smoke.npz"), EnvCfg(instr="mix"))
check_env(e, warn=True); print("check_env ok, obs", e.observation_space.shape)
# zero action == base candidate
E=e.E; o,_=e.reset(seed=3); base=E.base_pos(torch.zeros(1,dtype=torch.long,device=E.dev)); 
tot=0
for t in range(8):
    o,r,d,tr,inf=e.step(np.zeros(10)); tot+=r
    if d: break
print("zero-action return", tot, "pos==base", float((torch.as_tensor(e._pos).to(E.dev)-base[0]).abs().max()))
v = RefineVecEnv(str(C.CACHE/"_smoke.npz"), n_envs=256, cfg=EnvCfg(), scorer=E.S)
o=v.reset(); t=time.time(); rets=[]; n=0
for s in range(100):
    o,r,d,info=v.step(np.random.uniform(-1,1,(256,10)).astype(np.float32)); n+=256
    rets += [i["dU"] for i in info if "dU" in i]
torch.cuda.synchronize(); print("steps/s", n/(time.time()-t), "eps", len(rets), "mean dU random", np.mean(rets), "obs finite", np.isfinite(o).all(), o.min(), o.max())
