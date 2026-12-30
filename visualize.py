"""Visualize mutual feature matches: green correct, red incorrect, grey optional nonmutual."""
import argparse
from pathlib import Path
import torch
from PIL import Image,ImageDraw
from hpatches import HPatchesPairs
from evaluate import load_checkpoint, detect, match_descriptors
from geometry import warp, inside


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",required=True); p.add_argument("--ckpt",required=True)
    p.add_argument("--out",default="matches_v3.jpg"); p.add_argument("--size",type=int,default=None)
    p.add_argument("--pair",type=int,default=0); p.add_argument("--topk",type=int,default=200)
    p.add_argument("--tol",type=float,default=3.); p.add_argument("--nms-radius",type=int,default=1)
    p.add_argument("--score-threshold",type=float,default=0.)
    p.add_argument("--split",choices=["train","val","all"],default=None)
    p.add_argument("--show-nonmutual",action="store_true")
    a=p.parse_args()
    dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net,cfg=load_checkpoint(a.ckpt,dev); size=a.size or cfg.get("size",256)
    split=a.split or ("all" if cfg.get("val_data") else "val")
    ds=HPatchesPairs(a.data,size,split,cfg.get("val_ratio",.2),cfg.get("split_seed",42))
    b=ds[a.pair]
    with torch.no_grad():
        p1,d1=detect(net(b["image1"][None].to(dev)),a.topk,a.nms_radius,a.score_threshold)
        p2,d2=detect(net(b["image2"][None].to(dev)),a.topk,a.nms_radius,a.score_threshold)
        j,mutual=match_descriptors(d1,d2)
        q=warp(p1,b["H"].to(dev)); valid=inside(q,(size,size))
        if len(j):
            dist=(q-p2[j]).norm(dim=1)
            good=(dist<a.tol)&mutual&valid
        else:
            good=torch.zeros(len(p1),dtype=torch.bool,device=dev)
    im1=Image.fromarray((b["image1"].permute(1,2,0).numpy()*255).astype("uint8"))
    im2=Image.fromarray((b["image2"].permute(1,2,0).numpy()*255).astype("uint8"))
    canvas=Image.new("RGB",(2*size,size)); canvas.paste(im1,(0,0)); canvas.paste(im2,(size,0))
    draw=ImageDraw.Draw(canvas)
    for i in range(len(j)):
        if not bool(valid[i]) or (not bool(mutual[i]) and not a.show_nonmutual):
            continue
        x,y=p1[i].tolist(); u,v=p2[int(j[i])].tolist(); u+=size
        color=(0,200,0) if bool(good[i]) else (230,40,40) if bool(mutual[i]) else (160,160,160)
        draw.line((x,y,u,v),fill=color,width=1)
        draw.ellipse((x-2,y-2,x+2,y+2),fill=color); draw.ellipse((u-2,v-2,u+2,v+2),fill=color)
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True); canvas.save(out)
    print(f"Saved {out} | {b['name']} | keypoints {len(p1)}/{len(p2)} | correct mutual {int(good.sum())}")


if __name__=="__main__":
    main()
