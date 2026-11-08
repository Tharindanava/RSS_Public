import sys, math, itertools, numpy as np
sys.path.insert(0,"/marc-projects/Wearables/repos/RSS")
from rss_hpe import geometry as geo
from rss_hpe.datastore import DatasetStore
s=DatasetStore("outputs/hpe/datasets/main")
G=geo.signed_permutation_group()
signs4=[np.diag(d) for d in ([1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1])]
def pca_frame(q):
    v=geo.coherent_signs(q)[:,1:]
    v=v-v.mean(0)                       # analysis centering only
    w,V=np.linalg.eigh(v.T@v/len(v))    # ascending
    order=np.argsort(w)[::-1]
    A=V[:,order].T                      # rows = principal axes, axis0 = largest variance
    if np.linalg.det(A)<0: A[2]*=-1
    return A, w[order]
res=[]
ids=[c for c in s.case_ids("train",support="supported")][::22][:250]
for c in ids:
    o=s.observer(c); t=s.truth(c)
    A,w=pca_frame(o.q_r)
    d_signed=min(geo.geodesic_distance(S@A, t.a_true) for S in signs4)          # fixes sign ambiguity only (label = variance order)
    d_any=min(geo.geodesic_distance(g@A, t.a_true) for g in G)                    # also allows relabeling
    d_id=geo.geodesic_distance(np.eye(3), t.a_true)
    res.append((s.row(c)["regime"], math.degrees(d_signed), math.degrees(d_any), math.degrees(d_id), w[0]/max(w[1],1e-12), w[1]/max(w[2],1e-12)))
import pandas as pd
df=pd.DataFrame(res,columns=["regime","d_signed","d_anyG","d_identity","ev01","ev12"])
print("n",len(df))
print("frame error deg  [median]  signed-PCA:",round(df.d_signed.median(),1)," any-relabel PCA:",round(df.d_anyG.median(),1)," identity:",round(df.d_identity.median(),1))
for thr in (10,20,30,45):
    print(f"share within {thr:2d} deg: signed-PCA {np.mean(df.d_signed<thr):.2f}   any-relabel PCA {np.mean(df.d_anyG<thr):.2f}   identity {np.mean(df.d_identity<thr):.2f}")
print(df.groupby("regime")[["d_signed","d_anyG"]].median().round(1).to_string())
