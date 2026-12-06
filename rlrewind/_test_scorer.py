import numpy as np, torch, common as C, anchor_common as AC
from scorer import Scorer, Batch
c = dict(np.load(C.CACHE/"_smoke.npz"))
dev="cuda:0"; S=Scorer(dev); B=Batch(c,dev)
J = AC.TFGN(C.JUDGE_NAME, device=dev, calib=C.JUDGE_CALIB, tta=False)
wid=torch.arange(B.n,device=dev)
gt=torch.as_tensor(c["gt_pos"]).to(dev)
Xg=S.build_X(B,wid,gt)
base=torch.as_tensor(c["pos_base"][:,0]).to(dev)
Xb=S.build_X(B,wid,base)
pg=S.probs(B,wid,Xg,seeds=(42,1,2)); pb=S.probs(B,wid,Xb,seeds=(42,1,2))
mx=0; mp=0
for i,f in enumerate(c["fid"]):
    r=AC.load_rec(str(f),str(c["split"])); T=r["T"]; N=len(r["unit_idx"])
    Xo=r["X_obs"]; d=np.abs(Xg[i,:,:N].cpu().numpy()-Xo[T-32:T]).max(); mx=max(mx,d)
    Xr=AC.rebuild(r, c["pos_base"][i,0][None], AC.hp_for(r,"go",1))
    pr=J.probs_seed(Xr, r["team_n"], r["champ_n"])[:,0]          # [3,N] full-T input
    d2=np.abs(pb[:,i,:N].cpu().numpy()-pr).max(); mp=max(mp,d2)
    dX=np.abs(Xb[i,:,:N].cpu().numpy()-Xr[0,T-32:T]).max()
    print(f, T, N, "X_gt err %.4g"%d, "X_base err %.4g"%dX, "p err %.4g"%d2)
print("max X err", mx, "max p err", mp)
