import sys, numpy as np, torch
sys.path.insert(0,"/marc-projects/Wearables/repos/RSS")
torch.set_num_threads(8)
from rss_hpe.datastore import DatasetStore
from rss_hpe.losses.source_prior import load_prior, validate_frame_ranking
s=DatasetStore("outputs/hpe/datasets/main"); prior=load_prior("outputs/hpe/pilot/prior/prior.pt")
def run(regimes, clean, n=60):
    ids=[c for c in s.case_ids("val") if s.row(c)["regime"] in regimes][:n]
    cases=[]
    for c in ids:
        o=s.observer(c); t=s.truth(c)
        cases.append((t.q_r_clean if clean else o.q_r, o.fs, t.a_true))
    r=validate_frame_ranking(prior,cases,seed=0)
    return {k:(round(r[k]["frac_true_lowest"],2), round(r[k]["auc"],2)) for k in ("haar_random","axis_permutations","perturb_0.2")}, len(ids)
for name,reg in [("clean_independent",["clean_independent"]),("noisy_independent",["noisy_independent"]),("correlated_clean",["correlated_clean"])]:
    for clean in (True,False):
        print(f"{name:20s} {'CLEAN q' if clean else 'OBSERVED q'}", *run(reg,clean))

print("--- noisy_independent after MSSA denoising of the observed quaternions ---")
from rss_hpe.preprocessing import preprocess
from rss_hpe.records import SSASpec
ids=[c for c in s.case_ids("val") if s.row(c)["regime"]=="noisy_independent"][:60]
for sec, rank in [(0.5,6),(1.0,8),(0.25,4),(1.0,16)]:
    cases=[]
    for c in ids:
        o=s.observer(c); t=s.truth(c)
        w=int(round(sec*o.fs))
        try:
            q=preprocess(o,SSASpec(True,"quaternion_mssa",w,rank),"none").q
        except Exception as e:
            q=o.q_r
        cases.append((q,o.fs,t.a_true))
    r=validate_frame_ranking(prior,cases,seed=0)
    print(f"MSSA L={sec}s r={rank}", {k:(round(r[k]["frac_true_lowest"],2), round(r[k]["auc"],2)) for k in ("haar_random","axis_permutations","perturb_0.2")})
