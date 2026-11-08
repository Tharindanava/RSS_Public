import sys, math, time, numpy as np, torch
sys.path.insert(0,"/marc-projects/Wearables/repos/RSS")
from rss_hpe import geometry as geo
from rss_hpe.datastore import DatasetStore
s=DatasetStore("outputs/hpe/datasets/main"); G=geo.signed_permutation_group()
def pca_frame(q):
    v=geo.coherent_signs(q)[:,1:]; v=v-v.mean(0)
    w,V=np.linalg.eigh(v.T@v/len(v)); A=V[:,np.argsort(w)[::-1]].T
    if np.linalg.det(A)<0: A[2]*=-1
    return A
def axis_desc(th, fs):
    th=th-th.mean(0); n=len(th)
    out=[]
    for k in range(3):
        x=th[:,k]; sd=x.std()+1e-9
        X=np.abs(np.fft.rfft(x*np.hanning(n)))**2; f=np.fft.rfftfreq(n,1/fs); X[0]=0
        p=X/(X.sum()+1e-12); fc=(p*f).sum(); bw=math.sqrt(max((p*(f-fc)**2).sum(),0)); fd=f[int(np.argmax(X))]
        rough=np.sqrt(np.mean(np.diff(x)**2))*fs/sd
        out+= [math.log(sd), math.log(fd+0.02), math.log(fc+0.02), math.log(bw+0.02), math.log(rough+1e-3)]
    return out
def cand_feats(q, fs):
    A0=pca_frame(q); C=np.stack([g@A0 for g in G]); F=[]
    for A in C:
        th=geo.recover_source_angles(q,A); F.append(axis_desc(th,fs)+[math.log(fs)])
    return C,np.asarray(F,dtype=np.float32)
def build(ids):
    Cs,Fs,Ys,errs=[],[],[],[]
    for c in ids:
        o=s.observer(c); t=s.truth(c); C,F=cand_feats(o.q_r,o.fs)
        d=np.array([geo.geodesic_distance(A,t.a_true) for A in C]); Cs.append(C); Fs.append(F); Ys.append(int(np.argmin(d))); errs.append(np.degrees(d))
    return np.stack(Cs),np.stack(Fs),np.asarray(Ys),np.stack(errs)
t0=time.time()
tr=s.case_ids("train",support="supported")[::2]; va=s.case_ids("val",support="supported")[::2]
Ctr,Ftr,Ytr,Etr=build(tr); Cva,Fva,Yva,Eva=build(va); print("built",len(tr),len(va),round(time.time()-t0),"s")
print("oracle-G PCA frame error median (best candidate):", round(float(np.median(Eva.min(1))),1),"deg; within10:",round(float((Eva.min(1)<10).mean()),2),"within20:",round(float((Eva.min(1)<20).mean()),2))
mu,sd=Ftr.reshape(-1,Ftr.shape[-1]).mean(0),Ftr.reshape(-1,Ftr.shape[-1]).std(0)+1e-6
Xt=torch.tensor((Ftr-mu)/sd); Xv=torch.tensor((Fva-mu)/sd); yt=torch.tensor(Ytr); yv=torch.tensor(Yva)
torch.manual_seed(0)
net=torch.nn.Sequential(torch.nn.Linear(Xt.shape[-1],128),torch.nn.GELU(),torch.nn.Linear(128,128),torch.nn.GELU(),torch.nn.Linear(128,1))
opt=torch.optim.AdamW(net.parameters(),lr=2e-3,weight_decay=1e-3)
for ep in range(200):
    perm=torch.randperm(len(Xt))
    for i in range(0,len(Xt),128):
        idx=perm[i:i+128]; loss=torch.nn.functional.cross_entropy(net(Xt[idx]).squeeze(-1),yt[idx]); opt.zero_grad(); loss.backward(); opt.step()
    if ep%40==39:
        with torch.no_grad(): lv=net(Xv).squeeze(-1); acc=(lv.argmax(1)==yv).float().mean()
        pick=lv.argmax(1).numpy(); err=Eva[np.arange(len(pick)),pick]
        print(f"ep {ep+1} val top1 {float(acc):.2f}  chosen-candidate frame err median {np.median(err):.1f} deg  within5 {np.mean(err<5):.2f} within10 {np.mean(err<10):.2f} within20 {np.mean(err<20):.2f}  (chance top1 {1/24:.2f})")
