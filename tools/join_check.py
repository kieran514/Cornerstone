"""How well the two scale measures agree at every join of LoopMap windows (no ground truth)."""
import os
import sys, numpy as np
from pathlib import Path
O=(Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "loopmap/out"); L=(Path(os.environ.get("CORNERSTONE_DATA", str(Path(__file__).resolve().parents[2]))) / "lamaria")
def um(G,B):
    g,b=G-G.mean(0),B-B.mean(0); U,S,Vt=np.linalg.svd(g.T@b); d=np.sign(np.linalg.det(U@Vt)); D=np.array([1,1,d])
    s=(S*D).sum()/(b**2).sum(); e=g-s*b@(U@np.diag(D)@Vt).T
    return s,np.sqrt((e**2).sum()/(g**2).sum())
for n in ["0027","0020","0033","0018","s01","s02","s07","s08","s10","0020live","0018live","0033live","0027live","R_11_5cp"]:
    d=O/n if n!="R_11_5cp" else L/"runs"/n/"chunks"
    p=[dict(np.load(f)) for f in sorted(d.glob("chunk_*.npz"))]; rows=[]
    gt=np.load(L/"runs/R_11_5cp/causal_0.npz")["gt"][:,:2] if n=="R_11_5cp" else None
    for a,b in zip(p,p[1:]):
        sh=np.intersect1d(a["frames"],b["frames"]); i,j=np.searchsorted(a["frames"],sh),np.searchsorted(b["frames"],sh)
        r=np.median(np.log(a["depth"][i]/b["depth"][j]).reshape(len(sh),-1),1)
        G,B=a["poses"][i][:,:3,3],b["poses"][j][:,:3,3]; sc,mis=um(G,B)
        ext=2*np.sqrt(((G-G.mean(0))**2).sum(1).mean())
        rows.append((np.log(sc)-np.median(r),mis,ext/np.median(a["depth"][i]),ext,r.std(),np.linalg.norm(gt[sh[-1]]-gt[sh[0]]) if gt is not None else np.nan))
    r=np.array(rows)
    if not len(r): continue
    print(f"{n:9} {len(r):4} joins | cam vs depth: median {np.median(abs(r[:,0])):.3f} max {abs(r[:,0]).max():.2f} | misfit median {np.median(r[:,1]):.3f} max {r[:,1].max():.2f} | extent/depth median {np.median(r[:,2]):.2f} min {r[:,2].min():.3f}")
    if gt is not None:
        for k,q in enumerate(r,1): print("  join %2d cam/depth %.2f misfit %.3f extent/depth %.3f extent %.2f true %.1f m, depth-ratio spread %.2f"%(k,np.exp(q[0]),*q[1:4],q[5],q[4]))
