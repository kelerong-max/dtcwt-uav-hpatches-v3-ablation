"""V3: ResNet18 FPN + low-frequency-guided DTCWT + gated fusion.

Input: RGB float tensor [B,3,H,W] in [0,1], H/W divisible by 4.
Output detector and descriptors use a common stride-4 pixel-centre grid.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet18
from pytorch_wavelets import DTCWTForward


def resize(x, shape):
    return F.interpolate(x, size=shape, mode="bilinear", align_corners=False)


def block(cin, cout, kernel=3):
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, padding=kernel // 2, bias=False),
        nn.GroupNorm(8, cout), nn.ReLU(inplace=True))


class ResNetVisual(nn.Module):
    def __init__(self, pretrained=False, stages=3, channels=128):
        super().__init__()
        if stages not in (2, 3):
            raise ValueError("stages must be 2 or 3")
        try:
            from torchvision.models import ResNet18_Weights
            resnet = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        except ImportError:  # torchvision's older API
            resnet = resnet18(pretrained=pretrained)
        self.stages = stages
        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3 if stages == 3 else None
        self.laterals = nn.ModuleList([block(c, 64, 1) for c in [64,128,256][:stages]])
        self.fuse = nn.Sequential(block(64 * stages, channels), block(channels, channels))
        self.register_buffer("mean", torch.tensor([.485,.456,.406]).view(1,3,1,1))
        self.register_buffer("std", torch.tensor([.229,.224,.225]).view(1,3,1,1))

    def forward(self, rgb):
        l1 = self.layer1(self.stem((rgb - self.mean) / self.std))
        l2 = self.layer2(l1)
        feats = [l1, l2]
        if self.layer3 is not None:
            feats.append(self.layer3(l2))
        return self.fuse(torch.cat([
            resize(proj(f), l1.shape[-2:]) for proj, f in zip(self.laterals, feats)
        ], dim=1))


class DTCWTStructure(nn.Module):
    """Trainable multiscale high/low-frequency fusion, plus a fixed label prior."""
    def __init__(self, levels=3, in_ch=3, channels=64):
        super().__init__()
        if levels < 2:
            raise ValueError("At least two wavelet scales are required")
        self.levels = levels
        self.xfm = DTCWTForward(J=levels, biort="near_sym_a", qshift="qshift_a",
                                o_dim=2, ri_dim=-1, mode="symmetric")
        self.high = block(in_ch * 6 * levels, channels, 1)
        self.low = nn.Sequential(block(in_ch, 32), block(32, 32))
        self.low_gate = nn.Conv2d(32, channels, 1)
        self.fuse = nn.Sequential(block(channels + 32 + 2, channels), block(channels, channels))
        self.confidence = nn.Sequential(block(channels, 32), nn.Conv2d(32, 1, 1))
        # DTCWT orientation order; double angle makes opposite directions equivalent.
        theta = torch.tensor([15.,45.,75.,105.,135.,165.]) * math.pi / 180
        self.register_buffer("cos2", torch.cos(2*theta).view(1,6,1,1))
        self.register_buffer("sin2", torch.sin(2*theta).view(1,6,1,1))

    def forward(self, rgb, shape=None):
        lowpass, highpass = self.xfm(rgb)
        if shape is None:
            shape = (rgb.shape[-2] // 4, rgb.shape[-1] // 4)
        coeffs, levels = [], []
        for band in highpass:
            # B,C,6,h,w,2. Subtract epsilon floor so a flat image generates no label.
            amp = (torch.sqrt(band[...,0].square() + band[...,1].square() + 1e-12)
                   - 1e-6).clamp_min(0)
            b,c,o,h,w = amp.shape
            amp = resize(amp.reshape(b,c*o,h,w), shape).reshape(b,c,o,*shape)
            # Normalize per scale to avoid a fine/coarse scale dominating by amplitude.
            norm = amp / (amp.mean(dim=(1,2,3,4), keepdim=True) + 1e-4)
            coeffs.append(torch.log1p(norm).flatten(1,2))
            levels.append(norm.mean(dim=1))  # B,6,H/4,W/4
        stack = torch.stack(levels, dim=1)  # B,S,6,H/4,W/4
        energy = stack.mean(dim=1)
        strengths = stack.mean(dim=2)
        stability = (strengths.amin(dim=1,keepdim=True) /
                     (strengths.mean(dim=1,keepdim=True) + 1e-6)).clamp(0,1)
        # Directional dispersion (0: one dominant orientation, 1: diverse).
        # Local pooling allows adjacent directional structures to support one corner.
        orient = F.avg_pool2d(energy, 3, 1, 1, count_include_pad=False)
        den = orient.sum(1,keepdim=True)
        cs = (orient*self.cos2).sum(1,keepdim=True)
        sn = (orient*self.sin2).sum(1,keepdim=True)
        anisotropy = torch.sqrt(cs.square()+sn.square()+1e-12)/(den+1e-6)
        diversity = (1-anisotropy).clamp(0,1)
        diversity = torch.where(den>1e-5, diversity, torch.zeros_like(diversity))
        high = self.high(torch.cat(coeffs, dim=1))
        low = self.low(resize(lowpass, shape))
        # Low-frequency context guides the high-frequency channels.
        high = high * (1 + torch.sigmoid(self.low_gate(low)))
        structure = self.fuse(torch.cat([high, low, stability, diversity], dim=1))
        conf = self.confidence(structure).sigmoid()
        # Analytical label prior, detached in training (not dictated by detector scores).
        strength = energy.mean(1,keepdim=True)
        bounded = strength / (1+strength)
        prior = bounded * (0.15+0.85*stability) * (0.15+0.85*diversity)
        # Floor factors avoid rejecting valid points on elongated structures entirely.
        return structure, conf, energy, prior, stability, diversity


class DTCWTFeatureNet(nn.Module):
    stride = 4

    def __init__(self, desc_dim=128, levels=3, pretrained=False, stages=3):
        super().__init__()
        self.visual = ResNetVisual(pretrained=pretrained, stages=stages)
        self.dtcwt = DTCWTStructure(levels=levels)
        self.wave_proj = block(64,128,1)
        self.gate = nn.Sequential(block(128+64+1,64), nn.Conv2d(64,128,1), nn.Sigmoid())
        self.fuse = block(128,128)
        self.detector = nn.Conv2d(128,1,1)
        self.descriptor = nn.Conv2d(128,desc_dim,1)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 3 or min(x.shape[-2:]) < 32:
            raise ValueError("Expected B,3,H,W RGB input, minimum 32x32")
        if x.shape[-2] % 4 or x.shape[-1] % 4:
            raise ValueError("H and W must be divisible by 4")
        visual = self.visual(x)
        structure, conf, energy, prior, stability, diversity = self.dtcwt(x,visual.shape[-2:])
        gate = self.gate(torch.cat([visual,structure,conf],1))
        # Confidence explicitly limits wavelet influence; residual preserves RGB features.
        fused = self.fuse(visual + gate * conf * self.wave_proj(structure))
        return {"score": self.detector(fused).sigmoid(),
                "desc": F.normalize(self.descriptor(fused),p=2,dim=1),
                "confidence": conf, "orientation_energy": energy,
                "prior": prior, "stability": stability, "diversity": diversity}


def model_from_config(config, pretrained=False):
    """Reconstruct V3 architecture from its saved configuration."""
    return DTCWTFeatureNet(desc_dim=int(config.get("desc_dim",128)),
                          levels=int(config.get("levels",3)),
                          stages=int(config.get("stages",3)),
                          pretrained=pretrained)
