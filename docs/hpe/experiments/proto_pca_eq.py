import sys, math, numpy as np, torch
sys.path.insert(0,"/marc-projects/Wearables/repos/RSS")
torch.set_num_threads(4)
from rss_hpe import geometry as geo
from rss_hpe.datastore import DatasetStore
from rss_hpe.losses.objective import ObjectiveSpec, RSSObjective
from rss_hpe.losses.scales import LossScales
from rss_hpe.losses.source_prior import load_prior
from rss_hpe.solvers import Budget, solve_lbfgs, solve_pso
s=DatasetStore("outputs/hpe/datasets/main"); G=geo.signed_permutation_group()
prior=load_prior("outputs/hpe/pilot/prior/prior.pt"); scales=LossScales.load("outputs/hpe/pilot/scales.json")
def pca_frame(q):
    v=geo.coherent_signs(q)[:,1:]; v=v-v.mean(0)
    w,V=np.linalg.eigh(v.T@v/len(v)); A=V[:,np.argsort(w)[::-1]].T
    if np.linalg.det(A)<0: A[2]*=-1
    return A
def eqerr(A,At): return min(math.degrees(geo.geodesic_distance(A,g@At)) for g in G)
ids=s.case_ids("val",support="supported")[::12][:90]
rows=[]
for c in ids:
    o=s.observer(c); t=s.truth(c); q=geo.coherent_signs(o.q_r); A0=pca_frame(q)
    r={"pca_raw":eqerr(A0,t.a_true)}
    for recipe in ("legacy_corr","psd_prior"):
        obj=RSSObjective(q,o.fs,ObjectiveSpec(recipe,None,scales,None))
        # (a) PSO from identity (the portfolio baseline), 4000 units
        p=solve_pso(obj,np.zeros(3),Budget(4000),1,particles=32,inertia=0.7298,c1=1.49618,c2=1.49618)
        r[f"{recipe}:PSO_identity"]=eqerr(geo.exp_so3(p.omega),t.a_true)
        # (b) PSO with PCA frame as particle 0 (+25% local), 4000 units
        p2=solve_pso(obj,geo.log_so3(A0),Budget(4000),1,particles=32,inertia=0.7298,c1=1.49618,c2=1.49618)
        r[f"{recipe}:PSO_pca"]=eqerr(geo.exp_so3(p2.omega),t.a_true)
        # (c) L-BFGS from the PCA frame, 1200 units
        l=solve_lbfgs(obj,geo.log_so3(A0),Budget(1200),1,lr=1.0,history=20,restarts=1)
        r[f"{recipe}:LBFGS_pca"]=eqerr(geo.exp_so3(l.omega),t.a_true)
    rows.append(r)
import pandas as pd
df=pd.DataFrame(rows)
out=pd.DataFrame({"median_deg":df.median(),"within1":(df<1).mean(),"within5":(df<5).mean(),"within10":(df<10).mean()})
print("equivalence-aware frame error (min over 24 signed permutations), n=",len(df)); print(out.round(2).to_string())
