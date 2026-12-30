"""Evaluate V3 under the shared full-image HPatches protocol.

Protocol: topk=1000, coordinate-space NMS radius=4 pixels, and the metrics in
metrics.py.  This file intentionally remains separate from the original V3
evaluator, whose NMS radius is measured in stride-4 feature cells.
"""
import argparse, csv, json
import numpy as np
import torch
import torch.nn.functional as F

from hpatches import HPatchesPairs
from model import model_from_config
from metrics import pair_metrics, aggregate


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device)
    if ckpt.get("version") != "v3":
        raise ValueError("Expected a V3 checkpoint")
    net = model_from_config(ckpt.get("config", {}), pretrained=False).to(device)
    net.load_state_dict(ckpt["model"], strict=True)
    net.eval()
    return net, ckpt.get("config", {})


@torch.no_grad()
def detect(output, topk=1000, nms_radius=4.0, score_mode="score"):
    score = output["score"][0, 0]
    if score_mode == "score_x_confidence":
        score = score * output["confidence"][0, 0]
    elif score_mode != "score":
        raise ValueError("score_mode must be score or score_x_confidence")
    desc = output["desc"][0]
    h, w = score.shape
    yy, xx = torch.meshgrid(torch.arange(h, device=score.device),
                            torch.arange(w, device=score.device), indexing="ij")
    points = torch.stack([(xx.flatten().float() + .5) * 4 - .5,
                          (yy.flatten().float() + .5) * 4 - .5], 1)
    values = score.flatten()
    order = torch.argsort(values, descending=True)
    selected = []
    radius2 = float(nms_radius) ** 2
    for idx in order.tolist():
        p = points[idx]
        if all(float(((p - points[j]) ** 2).sum()) > radius2 for j in selected):
            selected.append(idx)
            if len(selected) >= topk:
                break
    if not selected:
        return np.empty((0, 2), np.float32), np.empty((0, desc.shape[0]), np.float32)
    ids = torch.tensor(selected, device=score.device)
    d = F.normalize(desc[:, ids // w, ids % w].T, dim=1)
    return points[ids].cpu().numpy().astype(np.float32), d.cpu().numpy().astype(np.float32)


@torch.no_grad()
def evaluate(net, dataset, device, topk, nms_radius, score_mode):
    rows = []
    for sample in dataset:
        x = sample["image1"][None].to(device)
        y = sample["image2"][None].to(device)
        p1, d1 = detect(net(x), topk, nms_radius, score_mode)
        p2, d2 = detect(net(y), topk, nms_radius, score_mode)
        H = sample["H"].cpu().numpy()
        shape = tuple(x.shape[-2:])
        row = pair_metrics(p1, d1, p2, d2, H, shape, shape)
        row.update(sequence=sample["name"], image2_index=int(sample["index"]))
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--score-mode", choices=["score", "score_x_confidence"], default="score")
    p.add_argument("--topk", type=int, default=1000)
    p.add_argument("--nms", type=float, default=4.0)
    p.add_argument("--size", type=int, default=None)
    p.add_argument("--split", choices=["all", "train", "val"], default="all")
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, cfg = load_checkpoint(a.ckpt, device)
    ds = HPatchesPairs(a.data, a.size or cfg.get("size", 256), a.split,
                       cfg.get("val_ratio", .2), cfg.get("split_seed", 42))
    rows = evaluate(net, ds, device, a.topk, a.nms, a.score_mode)
    summary = aggregate(rows)
    summary.update(protocol="unified_hpatches_full_image", score_mode=a.score_mode,
                   topk=a.topk, nms_radius_pixels=a.nms, pairs=len(rows))
    out = a.out
    import os
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out, "per_pair.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sorted(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
