"""V3 NMS keypoint detection, mutual descriptor matching, HPatches evaluation."""
import argparse
import torch
import torch.nn.functional as F
from hpatches import HPatchesPairs
from model import model_from_config
from geometry import warp, inside, hard_nms_mask


def load_checkpoint(path,device):
    ckpt=torch.load(path,map_location=device)
    cfg=ckpt.get("config",{})
    if ckpt.get("version")!="v3":
        raise ValueError("V3 has a new architecture. Train a new V3 checkpoint first.")
    net=model_from_config(cfg,pretrained=False).to(device)
    net.load_state_dict(ckpt["model"],strict=True)
    net.eval()
    return net,cfg


def detect(o,k,nms_radius=1,score_threshold=0.):
    """Hard NMS on stride-4 score map, top-k, direct descriptor gathering."""
    if k<1 or nms_radius<0:
        raise ValueError("topk must be positive and NMS radius nonnegative")
    s=o["score"][0,0]; d=o["desc"][0]; h,w=s.shape
    local=hard_nms_mask(s[None,None],nms_radius)[0,0]
    candidates=local&(s>score_threshold)
    vals,ids=s.masked_fill(~candidates,-1).flatten().topk(min(k,s.numel()))
    ids=ids[vals>=0]
    y=ids//w; x=ids%w
    p=torch.stack([(x.to(s.dtype)+.5)*4-.5,(y.to(s.dtype)+.5)*4-.5],1)
    z=F.normalize(d[:,y,x].T,dim=1)
    return p,z


def match_descriptors(d1,d2):
    """Mutual nearest-neighbour matching by cosine similarity."""
    if not len(d1) or not len(d2):
        return (torch.empty(0,dtype=torch.long,device=d1.device),
                torch.empty(0,dtype=torch.bool,device=d1.device))
    sim=d1@d2.T
    best=sim.argmax(1)
    mutual=torch.arange(len(d1),device=d1.device)==sim.argmax(0)[best]
    return best,mutual


def pair_metrics(p1,d1,p2,d2,H,image_shape,tol):
    q=warp(p1,H)
    valid=inside(q,image_shape)
    n=int(valid.sum())
    if n==0:
        return {"eligible":0,"repeatable":0,"correct":0,"mutual":0}
    if len(p2)==0:
        return {"eligible":n,"repeatable":0,"correct":0,"mutual":0}
    dist=torch.cdist(q[valid].contiguous(),p2.contiguous())
    repeatable=int((dist.amin(1)<tol).sum())
    j,mutual=match_descriptors(d1,d2)
    mv=mutual[valid]
    correct=int(((dist[torch.arange(n,device=q.device),j[valid]]<tol)&mv).sum())
    return {"eligible":n,"repeatable":repeatable,"correct":correct,"mutual":int(mv.sum())}


@torch.no_grad()
def evaluate_model(net,ds,device,topk=500,tol=3.,nms_radius=1,score_threshold=0.):
    net.eval()
    r,a=[],[]; nc,nm,eligible,total_points=0,0,0,0
    for sample in ds:
        x,y=sample["image1"][None].to(device),sample["image2"][None].to(device)
        p1,d1=detect(net(x),topk,nms_radius,score_threshold)
        p2,d2=detect(net(y),topk,nms_radius,score_threshold)
        m=pair_metrics(p1,d1,p2,d2,sample["H"].to(device),x.shape[-2:],tol)
        total_points+=len(p1)+len(p2)
        if m["eligible"]:
            r.append(m["repeatable"]/m["eligible"])
            a.append(m["correct"]/m["eligible"])
            nc+=m["correct"]; nm+=m["mutual"]; eligible+=m["eligible"]
    return {"pairs":len(ds),"valid_pairs":len(r),"eligible":eligible,
            "repeatability":sum(r)/len(r) if r else 0.,
            "matching_accuracy":sum(a)/len(a) if a else 0.,
            "mutual_precision":nc/nm if nm else 0.,
            "mean_points":total_points/max(2*len(ds),1)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",required=True); p.add_argument("--ckpt",required=True)
    p.add_argument("--size",type=int,default=None); p.add_argument("--topk",type=int,default=500)
    p.add_argument("--tol",type=float,default=3.); p.add_argument("--nms-radius",type=int,default=1)
    p.add_argument("--score-threshold",type=float,default=0.)
    p.add_argument("--split",choices=["train","val","all"],default=None)
    p.add_argument("--val-ratio",type=float,default=None); p.add_argument("--split-seed",type=int,default=None)
    a=p.parse_args()
    dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model,cfg=load_checkpoint(a.ckpt,dev)
    split=a.split or ("all" if cfg.get("val_data") else "val")
    ds=HPatchesPairs(a.data,a.size or cfg.get("size",256),split,
                     cfg.get("val_ratio",.2) if a.val_ratio is None else a.val_ratio,
                     cfg.get("split_seed",42) if a.split_seed is None else a.split_seed)
    m=evaluate_model(model,ds,dev,a.topk,a.tol,a.nms_radius,a.score_threshold)
    print(f"split={split} sequences={len(ds.sequences)} pairs={m['pairs']} valid_pairs={m['valid_pairs']}")
    print(f"Repeatability: {m['repeatability']:.4f} | Matching accuracy: {m['matching_accuracy']:.4f} | "
          f"Mutual precision: {m['mutual_precision']:.4f} | Points/image: {m['mean_points']:.1f}")
    if not m["valid_pairs"]:
        print("WARNING: no eligible reference points; metrics are not informative.")


if __name__=="__main__":
    main()
