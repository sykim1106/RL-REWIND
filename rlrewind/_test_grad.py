import time, numpy as np, torch, common as C
from env import Engine, EnvCfg
E=Engine(str(C.CACHE/"dev.npz"),256,EnvCfg(grad_obs=True,inst_norm="scale",rew_scale=10))
idx=torch.arange(256,device=E.dev); E.reset_idx(idx)
gp,gc=E.action_grad(idx)
print("g_phi abs mean",gp.abs().mean().item(),"max",gp.abs().max().item(),"g_c abs mean",gc.abs().mean().item())
# finite-difference check: step along +grad direction vs -grad
a=gp/gp.norm(dim=(1,2),keepdim=True).clamp(min=1e-9)*0.5
phi0=E.phi.clone()
import copy
st={k:getattr(E,k).clone() for k in ['j','bound','phi','cprev','risk_u','ep_ret']}
r1,_,i1,_=E.step(a); up=(i1['phi']-phi0)
for k,v in st.items(): setattr(E,k,v.clone())
r2,_,i2,_=E.step(-a); dn=(i2['phi']-phi0)
print("mean dPhi along +grad",up.mean().item()," along -grad",dn.mean().item(), "frac up>dn",(up>dn).float().mean().item())
t=time.time()
for _ in range(5): o=E.obs()
E.cfg.grad_obs=False
t2=time.time()
for _ in range(5): o2=E.obs()
torch.cuda.synchronize(); print('obs no-grad ms',(time.time()-t2)/5*1000)
torch.cuda.synchronize(); print("obs ms",(time.time()-t)/5*1000, o.shape)
