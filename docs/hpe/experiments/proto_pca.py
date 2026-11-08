import sys, math, numpy as np, torch
sys.path.insert(0,"/marc-projects/Wearables/repos/RSS")
torch.set_num_threads(4)
from rss_hpe import geometry as geo
from rss_hpe.datastore import DatasetStore
from rss_hpe.losses.objective import ObjectiveSpec, RSSObjective
from rss_hpe.losses.scales import LossScales
from rss_hpe.losses.source_prior import load_prior
from rss_hpe.solvers import Budget, solve_lbfgs, solve_pso
from rss_hpe.rewards import evaluate_result
from rss_hpe.records import HPEResult
s=DatasetStore("outputs/hpe/datasets/main"); G=geo.signed_permutation_group()
prior=load_prior("outputs/hpe/pilot/prior/prior.pt"); scales=LossScales.load("outputs/hpe/pilot/scales.json")
def pca_frame(q):
    v=geo.coherent_signs(q)[:,1:]; v=v-v.mean(0)
    w,V=np.linalg.eigh(v.T@v/len(v)); A=V[:,np.argsort(w)[::-1]].T
    if np.linalg.det(A)<0: A[2]*=-1
    return A
def run(recipe,c):
    o=s.observer(c); t=s.truth(c); q=geo.coherent_signs(o.q_r)
    obj=RSSObjective(q,o.fs,ObjectiveSpec(recipe,None,scales,prior if "prior" in recipe and "psd" not in recipe else None))
    A0=pca_frame(q); cand=np.stack([g@A0 for g in G])
    with torch.no_grad(): vals=obj(torch.as_tensor(cand)).numpy()
    order=np.argsort(vals)
    best=cand[order[0]]
    d0=math.degrees(geo.geodesic_distance(best,t.a_true))
    # local refinement from top-2 candidates with L-BFGS
    outs=[]
    for k in order[:2]:
        b=Budget(1200); r=solve_lbfgs(obj,geo.log_so3(cand[k]),b,0,lr=1.0,history=20,restarts=1); outs.append(r)
    r=min(outs,key=lambda r:r.loss); A=geo.exp_so3(r.omega)
    d1=math.degrees(geo.geodesic_distance(A,t.a_true))
    return d0,d1
ids=s.case_ids("train",support="supported")[::30][:60]
for recipe in ("psd_prior","joint_prior","legacy_corr"):
    r=np.array([run(recipe,c) for c in ids])
    print(f"{recipe:12s} best-of-24 frame err median {np.median(r[:,0]):6.1f} deg  within10 {np.mean(r[:,0]<10):.2f} | after LBFGS median {np.median(r[:,1]):6.1f} within1 {np.mean(r[:,1]<1):.2f} within5 {np.mean(r[:,1]<5):.2f} within10 {np.mean(r[:,1]<10):.2f}")
