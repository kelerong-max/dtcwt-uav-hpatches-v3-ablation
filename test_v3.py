"""Run: python -m unittest -v test_v3.py"""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import torch
from geometry import grid_points,warp,sample_map,warp_map,hard_nms_mask
from hpatches import sequence_split
from model import DTCWTFeatureNet
from losses import candidate_heatmap,paired_targets,compute_losses
from evaluate import detect,pair_metrics


class V3Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_grid_identity(self):
        f=torch.arange(16,dtype=torch.float32).view(1,1,4,4)
        H=torch.eye(3).unsqueeze(0)
        p=grid_points(4,4,f.device)
        self.assertTrue(torch.allclose(sample_map(f,p,(16,16))[0,:,0],f.flatten()))
        self.assertTrue(torch.allclose(warp(p,H[0]),p))
        out,valid=warp_map(f,H,(16,16))
        self.assertTrue(bool(valid.all()))
        self.assertTrue(torch.allclose(out,f,atol=1e-6))
        H[0,0,2]=4
        out,valid=warp_map(f,H,(16,16))
        self.assertTrue(torch.allclose(out[:,:,:,1:],f[:,:,:,:-1],atol=1e-6))
        self.assertFalse(bool(valid[:,:,:,0].any()))

    def test_pseudo_labels_and_nms(self):
        e=torch.zeros(1,1,8,8)
        self.assertEqual(candidate_heatmap(e).sum().item(),0)
        e[0,0,2,2]=1; e[0,0,5,5]=.6
        t=candidate_heatmap(e)
        t1,t2,m1,m2=paired_targets(e,e,torch.eye(3)[None],(32,32))
        self.assertEqual(t.sum().item(),2)
        self.assertTrue(torch.equal(t1,t)); self.assertTrue(torch.equal(t2,t))
        self.assertTrue(bool(m1.all() and m2.all()))
        flat=torch.ones(1,1,7,7)
        self.assertLess(hard_nms_mask(flat).sum().item(),49)

    def test_detect_and_match(self):
        s=torch.zeros(1,1,4,4)
        s[0,0,1,1]=.9; s[0,0,3,3]=.8
        d=torch.zeros(1,2,4,4)
        d[0,0,1,1]=1; d[0,1,3,3]=1
        p,z=detect({"score":s,"desc":d},5,1)
        self.assertTrue(torch.equal(p,torch.tensor([[5.5,5.5],[13.5,13.5]])))
        self.assertTrue(torch.equal(z,torch.eye(2)))
        m=pair_metrics(p,z,p,z,torch.eye(3),(16,16),3.)
        self.assertEqual(m,{"eligible":2,"repeatable":2,"correct":2,"mutual":2})

    def test_sequence_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            for typ in ["i","v"]:
                for n in range(5):
                    p=Path(tmp)/f"{typ}_{n}"; p.mkdir()
                    for filename in ["1.ppm","2.ppm","H_1_2"]:
                        (p/filename).touch()
            a=sequence_split(tmp,"train",.2,42); b=sequence_split(tmp,"val",.2,42)
            self.assertFalse(set(a)&set(b))
            self.assertEqual(len(a)+len(b),10)
            self.assertEqual(a,sequence_split(tmp,"train",.2,42))

    def test_forward_backward(self):
        net=DTCWTFeatureNet(pretrained=False,stages=3)
        x=torch.rand(2,3,64,64)
        o=net(x)
        self.assertEqual(o["score"].shape,(2,1,16,16))
        self.assertEqual(o["desc"].shape,(2,128,16,16))
        self.assertEqual(o["confidence"].shape,(2,1,16,16))
        for v in o.values():
            self.assertTrue(bool(torch.isfinite(v).all()))
        a=SimpleNamespace(pseudo_points=32,nms_radius=1,pseudo_geo_radius=1,
                          desc_points=32,temperature=.07,desc_weight=.2,conf_weight=.1,
                          geom_weight=.25,sparse_weight=.02,peak_weight=.05,
                          competition_weight=.1,dnms_weight=.1,dnms_temperature=.1)
        o1={k:v[:1] for k,v in o.items()}; o2={k:v[1:] for k,v in o.items()}
        loss,_=compute_losses(o1,o2,torch.eye(3)[None],(64,64),a)
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()
        self.assertTrue(all(bool(torch.isfinite(p.grad).all()) for p in net.parameters() if p.grad is not None))
        with torch.no_grad():
            self.assertEqual(DTCWTFeatureNet(stages=2).eval()(x[:1])["score"].shape,(1,1,16,16))


if __name__=="__main__":
    unittest.main()
