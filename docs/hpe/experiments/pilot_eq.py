import sys, numpy as np, pandas as pd
sys.path.insert(0,"/marc-projects/Wearables/repos/RSS")
from rss_hpe.archive import Archive
from rss_hpe.datastore import DatasetStore
s=DatasetStore("outputs/hpe/datasets/main")
df=Archive("outputs/hpe/pilot/archive/bank_train").to_frame()
df["regime"]=df.case_id.map(lambda c:s.row(c)["regime"])
sup=df[df.regime.isin(["clean_independent","noisy_independent","correlated_clean","correlated_noisy","known_rest_bias","true_offset_slow_motion","hybrid_hard"])]
g=sup.groupby("entry").agg(strict_rmse=("m_rmse_mean","median"),eq_rmse=("m_eq_rmse_mean","median"),eq_frame=("m_eq_frame_deg","median"),
   eq_within5=("m_eq_frame_deg",lambda x:(x<5).mean()),eq_within1=("m_eq_frame_deg",lambda x:(x<1).mean()),strict_within5=("m_frame_geodesic_deg",lambda x:(x<5).mean()),
   corr_strict=("m_abs_corr_strict_mean","mean"),corr_matched=("m_abs_corr_matched_mean","mean"))
print(g.sort_values("eq_frame").round(3).to_string())
print("\nby regime for pso_psd_prior / pso_legacy_corr (median eq_frame deg, share eq<5deg):")
for e in ("pso_psd_prior","pso_legacy_corr","lbfgs4_legacy_corr"):
    r=sup[sup.entry==e].groupby("regime").agg(eq_frame=("m_eq_frame_deg","median"),share5=("m_eq_frame_deg",lambda x:(x<5).mean()))
    print(e); print(r.round(2).T.to_string())
