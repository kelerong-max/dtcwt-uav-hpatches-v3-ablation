"""V3 HPatches training; versioned checkpoints, reproducible sequence split."""
import argparse
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from hpatches import HPatchesPairs
from model import model_from_config
from losses import compute_losses
from evaluate import evaluate_model


def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--data",required=True,help="HPatches root (folder of sequences)")
    p.add_argument("--val-data",default=None,help="Optional separate validation root; must not overlap train")
    p.add_argument("--epochs",type=int,default=20); p.add_argument("--size",type=int,default=256)
    p.add_argument("--batch",type=int,default=2); p.add_argument("--workers",type=int,default=0)
    p.add_argument("--out",default="dtcwt_hpatches_v3.pt")
    p.add_argument("--lr",type=float,default=2e-4); p.add_argument("--backbone-lr",type=float,default=5e-5)
    p.add_argument("--pretrained",action="store_true",help="Load torchvision ImageNet ResNet18 weights")
    p.add_argument("--stages",type=int,choices=[2,3],default=3)
    p.add_argument("--levels",type=int,default=3); p.add_argument("--desc-dim",type=int,default=128)
    p.add_argument("--val-ratio",type=float,default=.2); p.add_argument("--split-seed",type=int,default=42)
    p.add_argument("--seed",type=int,default=42); p.add_argument("--val-every",type=int,default=1)
    p.add_argument("--topk",type=int,default=500); p.add_argument("--tol",type=float,default=3.)
    p.add_argument("--temperature",type=float,default=.07); p.add_argument("--desc-points",type=int,default=512)
    p.add_argument("--pseudo-points",type=int,default=256)
    p.add_argument("--pseudo-geo-radius",type=int,default=1,help="Residual matching tolerance in stride-4 cells")
    p.add_argument("--nms-radius",type=int,default=1,help="3x3 NMS when radius=1")
    p.add_argument("--desc-weight",type=float,default=.2); p.add_argument("--conf-weight",type=float,default=.1)
    p.add_argument("--geom-weight",type=float,default=.25); p.add_argument("--sparse-weight",type=float,default=.02)
    p.add_argument("--peak-weight",type=float,default=.05); p.add_argument("--competition-weight",type=float,default=.1)
    p.add_argument("--dnms-weight",type=float,default=.1); p.add_argument("--dnms-temperature",type=float,default=.1)
    p.add_argument("--device",choices=["auto","cuda","cpu"],default="auto")
    a=p.parse_args()
    if min(a.epochs,a.batch,a.val_every,a.topk,a.desc_points,a.pseudo_points,a.desc_dim)<1:
        p.error("epochs, batch, val-every, topk, desc-points, pseudo-points and desc-dim must be positive")
    if min(a.nms_radius,a.pseudo_geo_radius,a.workers)<0 or min(a.temperature,a.dnms_temperature,a.lr,a.backbone_lr,a.tol)<=0:
        p.error("Invalid radius, workers, temperature, learning rate or tolerance")
    if a.levels<2:
        p.error("--levels must be >=2")
    for n,v in vars(a).items():
        if n.endswith("_weight") and v<0:
            p.error(f"--{n.replace('_','-')} must be nonnegative")
    return a


def checkpoint(path,net,opt,scheduler,ep,cfg,metrics):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    torch.save({"version":"v3","model":net.state_dict(),"config":cfg,
                "optimizer":opt.state_dict(),"scheduler":scheduler.state_dict(),
                "epoch":ep,"metrics":metrics},tmp)
    tmp.replace(path)


def main():
    a=parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    device=torch.device("cuda" if a.device=="auto" and torch.cuda.is_available() else
                        "cpu" if a.device=="auto" else a.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if a.val_data:
        train=HPatchesPairs(a.data,a.size,"all")
        val=HPatchesPairs(a.val_data,a.size,"all")
        if {p.name for p in train.sequences}&{p.name for p in val.sequences}:
            raise ValueError("Train/validation sequence names overlap; use disjoint roots")
    else:
        train=HPatchesPairs(a.data,a.size,"train",a.val_ratio,a.split_seed)
        val=HPatchesPairs(a.data,a.size,"val",a.val_ratio,a.split_seed)
    overlap={p.resolve() for p in train.sequences}&{p.resolve() for p in val.sequences}
    if overlap:
        raise RuntimeError("Training/validation sequences overlap")
    gen=torch.Generator().manual_seed(a.seed)
    dl=DataLoader(train,batch_size=a.batch,shuffle=True,num_workers=a.workers,
                  pin_memory=device.type=="cuda",generator=gen)
    net=model_from_config(vars(a),pretrained=a.pretrained).to(device)
    # Only reused ResNet layers get the smaller LR when initialized from ImageNet.
    backbone=list(net.visual.stem.parameters())+list(net.visual.layer1.parameters())+list(net.visual.layer2.parameters())
    if net.visual.layer3 is not None:
        backbone+=list(net.visual.layer3.parameters())
    bb_ids={id(p) for p in backbone}
    other=[p for p in net.parameters() if id(p) not in bb_ids]
    optimizer=torch.optim.AdamW([{"params":backbone,"lr":a.backbone_lr if a.pretrained else a.lr},
                                 {"params":other,"lr":a.lr}],weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=a.epochs,eta_min=1e-6)
    nparam=sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"V3 | device={device} | trainable={nparam:,} | ResNet18 stages={a.stages} | pretrained={a.pretrained}")
    print(f"Train: {len(train.sequences)} sequences, {len(train)} pairs | "
          f"Val: {len(val.sequences)} sequences, {len(val)} pairs")
    out=Path(a.out); last=out.with_name(out.stem+"_last"+out.suffix)
    best=-1.; metrics={}
    for epoch in range(1,a.epochs+1):
        net.train(); totals={}; seen=0
        for batch in dl:
            x,y,H=(batch[k].to(device,non_blocking=True) for k in ("image1","image2","H"))
            # One shared forward reduces duplicated BatchNorm updates.
            joint=net(torch.cat([x,y],dim=0))
            o1={k:v[:len(x)] for k,v in joint.items()}
            o2={k:v[len(x):] for k,v in joint.items()}
            loss,parts=compute_losses(o1,o2,H,x.shape[-2:],a)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}: {batch['name']}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
            optimizer.step()
            for k,v in {"loss":loss,**parts}.items():
                totals[k]=totals.get(k,0.)+float(v.detach())*len(x)
            seen+=len(x)
        scheduler.step()
        avg={k:v/seen for k,v in totals.items()}
        print(f"Epoch {epoch:03d}/{a.epochs:03d} | loss {avg['loss']:.4f} | det {avg['det']:.4f} | "
              f"desc {avg['desc']:.4f} | conf {avg['conf']:.4f} | geom {avg['geom']:.4f} | "
              f"pseudo/img {avg['positives']:.1f}",flush=True)
        if epoch%a.val_every==0 or epoch==a.epochs:
            metrics=evaluate_model(net,val,device,a.topk,a.tol,a.nms_radius)
            score=metrics["matching_accuracy"]
            print(f"  Val repeatability {metrics['repeatability']:.4f} | match {score:.4f} | "
                  f"precision {metrics['mutual_precision']:.4f} | points {metrics['mean_points']:.1f}",flush=True)
            if metrics["valid_pairs"] and score>best:
                best=score
                checkpoint(out,net,optimizer,scheduler,epoch,vars(a),metrics)
                print(f"  Best checkpoint: {out}",flush=True)
        checkpoint(last,net,optimizer,scheduler,epoch,vars(a),metrics)
    if best<0:
        print("WARNING: no valid validation keypoints; only the last checkpoint is available.")
    print(f"Training finished. Last checkpoint: {last}")


if __name__=="__main__":
    main()
