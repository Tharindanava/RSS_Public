import sys, json, collections, numpy as np
sys.path.insert(0,"/marc-projects/Wearables/repos/RSS")
from rss_hpe.datastore import DatasetStore
s=DatasetStore("outputs/hpe/datasets/main")
rows=[]
ids=s.case_ids("train")[::4]+s.case_ids("val")[::2]+s.case_ids("test")[::2]   # a deterministic ~45% sample is plenty for coverage
for c in ids:
    r=s.row(c); t=s.truth(c); m=t.private_metadata
    th=t.theta_s
    corr=np.corrcoef(th.T); off=corr[np.triu_indices(3,1)]
    rows.append(dict(regime=r["regime"],support=r["support"],fs=r["fs"],dur=r["n_samples"]/r["fs"],
        max_abs_rho=float(np.abs(off).max()), peak=float(np.abs(th-th.mean(0)).max()), pitch=float(np.abs(th[:,1]).max()),
        noise=m.get("corruption",{}).get("noise_rms_realized_rad",np.nan), bias=m.get("corruption",{}).get("bias0_norm_rad",np.nan),
        outl=m.get("corruption",{}).get("outlier_fraction_realized",np.nan), offset=float(np.abs(th.mean(0)).max()),
        lagged=m.get("max_abs_lagged_corr", np.nan)))
import pandas as pd
df=pd.DataFrame(rows)
print("n sampled", len(df))
print(df.groupby("support")[["max_abs_rho","peak","pitch","noise","bias","outl","offset"]].median().round(3))
print(df.groupby("regime")[["max_abs_rho","peak","pitch","noise","bias","outl","offset"]].median().round(3))
print("fs share", df.fs.value_counts(normalize=True).round(2).to_dict(), "duration range", round(df.dur.min(),1), round(df.dur.max(),1))
q=lambda x:[round(float(v),3) for v in np.nanpercentile(x,[5,50,95])]
sup=df[df.support=="supported"]
print("supported: max|rho| p5/50/95",q(sup.max_abs_rho),"noise",q(sup.noise[sup.noise>0]),"share noise==0",round(float((sup.noise==0).mean()),2),"bias>0",round(float((sup.bias>0).mean()),2),"peak",q(sup.peak),"pitch max",round(float(sup.pitch.max()),3))
print("share |rho|>0.5:", round(float((sup.max_abs_rho>0.5).mean()),2), " |rho|>0.8:", round(float((sup.max_abs_rho>0.8).mean()),2))
df.to_csv("outputs/hpe/pilot/reports/coverage_sample.csv",index=False)
