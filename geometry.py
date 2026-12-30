"""Shared pixel-centre coordinate system for training, evaluation and visualization."""
import torch
import torch.nn.functional as F


def grid_points(h,w,device,stride=4,dtype=torch.float32):
    yy,xx=torch.meshgrid(torch.arange(h,device=device,dtype=dtype),
                         torch.arange(w,device=device,dtype=dtype),indexing="ij")
    return torch.stack([(xx.flatten()+.5)*stride-.5,(yy.flatten()+.5)*stride-.5],-1)


def warp(points,H):
    """Points (...,N,2), H (...,3,3). NaN marks points at infinity."""
    q=torch.cat([points,torch.ones_like(points[...,:1])],-1)@H.transpose(-1,-2)
    z=q[...,2:]
    z=torch.where(z.abs()>1e-7,z,torch.full_like(z,float("nan")))
    return q[...,:2]/z


def inside(points,shape):
    h,w=shape
    return (torch.isfinite(points).all(-1)&(points[...,0]>=0)&(points[...,0]<=w-1)&
            (points[...,1]>=0)&(points[...,1]<=h-1))


def normalized_grid(points,image_shape):
    h,w=image_shape
    return torch.stack([2*(points[...,0]+.5)/w-1,2*(points[...,1]+.5)/h-1],-1)


def sample_map(feature,points,image_shape,mode="bilinear",padding_mode="border"):
    """feature [B,C,Hf,Wf], points [B,N,2] in original image pixels -> [B,N,C]."""
    if points.ndim==2:
        points=points.unsqueeze(0)
    grid=normalized_grid(points,image_shape)
    grid=torch.nan_to_num(grid,nan=2.,posinf=2.,neginf=-2.)
    out=F.grid_sample(feature,grid.unsqueeze(2),mode=mode,align_corners=False,
                      padding_mode=padding_mode)
    return out.squeeze(-1).transpose(1,2)


def warp_map(source,H_source_to_target,image_shape,target_shape=None,mode="bilinear"):
    """Inverse-warp a source map into target coordinates, with valid-pixel mask."""
    b,c,h,w=source.shape
    ht,wt=target_shape or (h,w)
    p=grid_points(ht,wt,source.device,stride=image_shape[0]/ht,dtype=source.dtype)
    # Current pipeline uses square images; support non-square maps with separate stride.
    p[:,0]=(p[:,0]+.5)*((image_shape[1]/wt)/(image_shape[0]/ht))-.5
    p=p.unsqueeze(0).expand(b,-1,-1)
    q=warp(p,torch.linalg.inv(H_source_to_target))
    valid=inside(q,image_shape).reshape(b,1,ht,wt)
    out=sample_map(source,q,image_shape,mode=mode,padding_mode="zeros")
    return out.transpose(1,2).reshape(b,c,ht,wt),valid

def hard_nms_mask(score,radius=1):
    """Local maximum mask with deterministic tie-breaking on flat plateaux."""
    if radius<0:
        raise ValueError("radius must be nonnegative")
    h,w=score.shape[-2:]
    # Score is normally float32. A sub-float32 tie-breaker resolves equal values.
    tie=torch.arange(h*w,device=score.device,dtype=torch.float64).reshape(h,w)
    rank=score.to(torch.float64)+tie/max(h*w,1)*1e-12
    return rank==F.max_pool2d(rank,2*radius+1,1,radius)
