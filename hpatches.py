"""HPatches pairs with reproducible sequence-level split (no pair leakage)."""
from pathlib import Path
import random
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor


def sequence_split(root, split="all", val_ratio=0.2, seed=42):
    paths = [p for p in sorted(Path(root).iterdir()) if p.is_dir() and
             (p/"1.ppm").is_file() and any((p/f"{j}.ppm").is_file() and
             (p/f"H_1_{j}").is_file() for j in range(2,7))]
    if not paths:
        raise FileNotFoundError(f"No HPatches sequences in {root}")
    if split == "all":
        return paths
    if split not in ("train","val"):
        raise ValueError("split must be train, val or all")
    if not 0 < val_ratio < 1 or len(paths) < 2:
        raise ValueError("A sequence split needs >=2 sequences and 0 < val_ratio < 1")
    rng = random.Random(seed)
    # Stratify by illumination/viewpoint where names follow HPatches conventions.
    groups = {}
    for p in paths:
        key = p.name.split("_",1)[0]
        groups.setdefault(key,[]).append(p)
    val = set()
    for group in groups.values():
        rng.shuffle(group)
        if len(group)>=2:
            n = max(1,min(len(group)-1, round(len(group)*val_ratio)))
            val.update(group[:n])
    if not val:
        rng.shuffle(paths)
        val = set(paths[:max(1,min(len(paths)-1,round(len(paths)*val_ratio)))])
    return sorted(p for p in paths if (p in val)==(split=="val"))


def resize_matrix(w,h,size):
    # Pixel-centre correspondence for PIL resize and align_corners=False sampling.
    sx,sy = size/w,size/h
    return np.array([[sx,0,(sx-1)/2],[0,sy,(sy-1)/2],[0,0,1]],dtype=np.float64)


class HPatchesPairs(Dataset):
    def __init__(self,root,size=256,split="all",val_ratio=0.2,seed=42):
        if size<32 or size%4:
            raise ValueError("size must be >=32 and divisible by 4")
        self.size=size
        self.sequences=sequence_split(root,split,val_ratio,seed)
        self.items=[]
        for path in self.sequences:
            for j in range(2,7):
                p2,hf=path/f"{j}.ppm",path/f"H_1_{j}"
                if p2.is_file() and hf.is_file():
                    self.items.append((path/"1.ppm",p2,hf,path.name,j))
        if not self.items:
            raise FileNotFoundError(f"No valid pairs for {split} in {root}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self,i):
        p1,p2,hf,name,j=self.items[i]
        with Image.open(p1) as a:
            a=a.convert("RGB"); w,h=a.size
            a=a.resize((self.size,self.size),Image.Resampling.BILINEAR)
        with Image.open(p2) as b:
            b=b.convert("RGB"); w2,h2=b.size
            b=b.resize((self.size,self.size),Image.Resampling.BILINEAR)
        H=np.loadtxt(hf,dtype=np.float64)
        if H.shape!=(3,3) or not np.isfinite(H).all() or abs(np.linalg.det(H))<1e-14:
            raise ValueError(f"Invalid homography: {hf}")
        H=resize_matrix(w2,h2,self.size) @ H @ np.linalg.inv(resize_matrix(w,h,self.size))
        if abs(H[2,2])>1e-10:
            H/=H[2,2]
        return {"image1":to_tensor(a),"image2":to_tensor(b),"H":torch.tensor(H,dtype=torch.float32),
                "name":name,"index":j}
