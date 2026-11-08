import sys, numpy as np, pandas as pd
sys.path.insert(0,"/marc-projects/Wearables/repos/RSS")
from rss_hpe.archive import Archive
from rss_hpe.datastore import DatasetStore
s=DatasetStore("outputs/hpe/datasets/main")
a=Archive("outputs/hpe/pilot/archive/bank_train"); df=a.to_frame()
df["regime"]=df.case_id.map(lambda c:s.row(c)["regime"]); df["support"]=df.case_id.map(lambda c:s.row(c)["support"])
print("rows",len(df),"cases",df.case_id.nunique(),"status",df.status.value_counts().to_dict())
print(df.failure_reason.dropna().value_counts().head(5).to_dict())
m=df.groupby(["case_id","entry"]).agg(reward=("reward","mean"),rmse=("m_rmse_mean","mean"),succ=("m_success","mean"),frame=("m_frame_geodesic_deg","mean"),work=("c_work_units","mean")).reset_index()
m["regime"]=m.case_id.map(lambda c:s.row(c)["regime"])
sup=m[m.regime.isin(["clean_independent","noisy_independent","correlated_clean","correlated_noisy","known_rest_bias","true_offset_slow_motion","hybrid_hard"])]
t=sup.groupby("entry").agg(reward=("reward","mean"),med_rmse=("rmse","median"),success=("succ","mean"),frame=("frame","mean"),n=("reward","size")).sort_values("reward",ascending=False)
print(t.round(3).to_string())
piv=sup.pivot(index="case_id",columns="entry",values="reward")
best=piv.idxmax(axis=1).value_counts(); print("\nbest-entry counts per case:\n",best.to_string())
print("\noracle mean reward", round(piv.max(axis=1).mean(),3), "| best fixed", round(piv.mean().max(),3), "(",piv.mean().idxmax(),") | random-entry mean", round(np.nanmean(piv.values),3))
print("per-case reward spread over entries (mean std):", round(piv.std(axis=1).mean(),3))
print("\nmean reward by regime x entry (top 4 columns):")
reg=sup.pivot_table(index="regime",columns="entry",values="reward",aggfunc="mean")
print(reg[t.index[:5]].round(2).to_string())
print("\nsuccess rate overall:", round(float(sup.succ.mean()),4), " cases with any success:", int((piv.index.isin(sup[sup.succ>0].case_id)).sum()),"/",len(piv))
# seed variability: same case/entry different seeds
sd=df.groupby(["case_id","entry"]).reward.std().dropna()
print("within (case,entry) std across 2 seeds: mean", round(sd.mean(),3))
