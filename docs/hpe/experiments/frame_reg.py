import sys, math, numpy as np, torch, time
sys.path.insert(0,"/marc-projects/Wearables/repos/RSS")
from rss_hpe.config import ExperimentConfig
from rss_hpe.datastore import DatasetStore
from rss_hpe.pipeline import RunPaths, load_stats, load_table
from rss_hpe import geometry as geo
cfg=ExperimentConfig.load("configs/hpe/pilot.yaml"); s=DatasetStore("outputs/hpe/datasets/main"); paths=RunPaths("outputs/hpe/pilot")
stats=load_stats(paths,cfg)
def data(split):
    t=load_table(paths,split,stats); ids=[c for c in t.case_ids if s.row(c)["support"]=="supported"]
    x,_=t.rows(ids); A=np.stack([s.truth(c).a_true for c in ids]); return ids,x,A
t0=time.time(); ids_tr,x_tr,A_tr=data("train"); ids_va,x_va,A_va=data("val"); print("data",len(ids_tr),len(ids_va),round(time.time()-t0,1),"s")
dev="cuda"
def rot6d(m):
    a,b=m[:,:3],m[:,3:]
    e1=torch.nn.functional.normalize(a,dim=-1); e2=torch.nn.functional.normalize(b-(e1*b).sum(-1,keepdim=True)*e1,dim=-1); e3=torch.cross(e1,e2,dim=-1)
    return torch.stack([e1,e2,e3],dim=1)   # rows e1,e2,e3 (a proper rotation)
def geod(R,T):
    M=R@T.transpose(1,2); c=((M.diagonal(dim1=1,dim2=2).sum(-1)-1)/2).clamp(-1+1e-7,1-1e-7); return torch.acos(c)
torch.manual_seed(0)
X=torch.tensor(x_tr,device=dev); T=torch.tensor(A_tr,dtype=torch.float32,device=dev); Xv=torch.tensor(x_va,device=dev); Tv=torch.tensor(A_va,dtype=torch.float32,device=dev)
net=torch.nn.Sequential(torch.nn.Linear(X.shape[1],512),torch.nn.GELU(),torch.nn.Dropout(0.1),torch.nn.Linear(512,256),torch.nn.GELU(),torch.nn.Linear(256,6)).to(dev)
opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-3); best=1e9
for ep in range(150):
    net.train(); perm=torch.randperm(len(X),device=dev)
    for i in range(0,len(X),256):
        idx=perm[i:i+256]; loss=geod(rot6d(net(X[idx])),T[idx]).mean(); opt.zero_grad(); loss.backward(); opt.step()
    if ep%10==9 or ep==149:
        net.eval()
        with torch.no_grad(): dv=torch.rad2deg(geod(rot6d(net(Xv)),Tv)).cpu().numpy()
        print(f"ep {ep+1:3d} train {math.degrees(float(loss)):6.1f}  val median {np.median(dv):6.1f} deg  within10 {np.mean(dv<10):.2f} within20 {np.mean(dv<20):.2f} within45 {np.mean(dv<45):.2f}")
