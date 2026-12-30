"""DTCWT pseudo-labels, pair geometry and detector/descriptor losses."""
import torch
import torch.nn.functional as F
from geometry import warp, inside, warp_map, sample_map, grid_points, hard_nms_mask


@torch.no_grad()
def candidate_heatmap(prior,max_points=256,radius=1,relative_threshold=.05):
    """Sparse local maxima of the fixed multi-scale/directional prior."""
    if max_points < 1 or radius < 0:
        raise ValueError("max_points must be positive and radius nonnegative")
    b,_,h,w=prior.shape
    local=hard_nms_mask(prior,radius)
    cutoff=relative_threshold*prior.flatten(1).amax(1).view(b,1,1,1)
    valid=local&(prior>cutoff)&(prior>1e-6)
    v,ix=prior.masked_fill(~valid,-1).flatten(1).topk(min(max_points,h*w),dim=1)
    target=torch.zeros_like(prior)
    target.flatten(1).scatter_(1,ix,(v>0).to(prior.dtype))
    return target


@torch.no_grad()
def paired_targets(prior1,prior2,H,image_shape,max_points=256,radius=1,geo_radius=1):
    """Keep visible candidates with a corresponding candidate nearby in the other
    view; preserve out-of-overlap candidates; ignore unverified overlapping peaks.
    Non-candidate positions remain detector background.
    """
    c1=candidate_heatmap(prior1,max_points,radius)
    c2=candidate_heatmap(prior2,max_points,radius)
    kernel=2*geo_radius+1
    n1=F.max_pool2d(c1,kernel,1,geo_radius)
    n2=F.max_pool2d(c2,kernel,1,geo_radius)
    support1,valid1=warp_map(n2,torch.linalg.inv(H),image_shape,mode="nearest")
    support2,valid2=warp_map(n1,H,image_shape,mode="nearest")
    t1=c1*((support1>.5)|(~valid1)).to(c1.dtype)
    t2=c2*((support2>.5)|(~valid2)).to(c2.dtype)
    m1=(c1==0)|(t1>0); m2=(c2==0)|(t2>0)
    return t1,t2,m1,m2


def balanced_detector_loss(pred,target,mask=None):
    mask=torch.ones_like(target,dtype=torch.bool) if mask is None else mask
    pos=(target*mask).sum()
    neg=mask.sum().to(pred.dtype)-pos
    wpos=(neg/pos.clamp_min(1)).clamp(1.,20.)
    weight=torch.where(target>.5,wpos,torch.ones_like(pred))*mask
    return F.binary_cross_entropy(pred,target,weight=weight,reduction="sum")/weight.sum().clamp_min(1)


def local_neighbour_max(score):
    b,c,h,w=score.shape
    # Exclude centre; pad with -1 (scores are probabilities).
    patches=F.unfold(F.pad(score,(1,1,1,1),value=-1.),3).view(b,c,9,h,w)
    return torch.cat([patches[:,:,:4],patches[:,:,5:]],dim=2).amax(2)


def local_competition_loss(score,target,margin=.05):
    local=local_neighbour_max(score)
    return (F.relu(local+margin-score)*target).sum()/target.sum().clamp_min(1.)


def differentiable_nms(score,temperature=.1):
    # Soft local competition; this is not the hard inference NMS.
    if temperature<=0:
        raise ValueError("temperature must be positive")
    return score*torch.sigmoid((score-local_neighbour_max(score))/temperature)


def response_regularization(score):
    return score.mean(), (score*(1-score)).mean()


def homography_consistency(score1,score2,H,image_shape):
    s12,m12=warp_map(score1,H,image_shape)
    s21,m21=warp_map(score2,torch.linalg.inv(H),image_shape)
    l12=(F.smooth_l1_loss(s12,score2,reduction="none")*m12).sum()/m12.sum().clamp_min(1)
    l21=(F.smooth_l1_loss(s21,score1,reduction="none")*m21).sum()/m21.sum().clamp_min(1)
    return .5*(l12+l21)


def info_nce(d1,d2,temperature=.07):
    logits=d1@d2.T/temperature
    labels=torch.arange(len(d1),device=d1.device)
    return .5*(F.cross_entropy(logits,labels)+F.cross_entropy(logits.T,labels))


def descriptor_loss(d1,d2,H,image_shape,max_points=512,temperature=.07):
    b,_,h,w=d1.shape
    p=grid_points(h,w,d1.device,stride=image_shape[0]/h,dtype=d1.dtype)
    p[:,0]=(p[:,0]+.5)*((image_shape[1]/w)/(image_shape[0]/h))-.5
    losses=[]
    for i in range(b):
        q=warp(p,H[i]); ids=torch.where(inside(q,image_shape))[0]
        if ids.numel()>max_points:
            ids=ids[torch.randperm(ids.numel(),device=ids.device)[:max_points]]
        if ids.numel()<2:
            continue
        a=F.normalize(sample_map(d1[i:i+1],p[ids],image_shape)[0],dim=1)
        bdesc=F.normalize(sample_map(d2[i:i+1],q[ids],image_shape)[0],dim=1)
        losses.append(info_nce(a,bdesc,temperature))
    return torch.stack(losses).mean() if losses else (d1.sum()+d2.sum())*0


def compute_losses(o1,o2,H,image_shape,args):
    t1,t2,m1,m2=paired_targets(o1["prior"],o2["prior"],H,image_shape,args.pseudo_points,
                               args.nms_radius,args.pseudo_geo_radius)
    det=.5*(balanced_detector_loss(o1["score"],t1,m1)+balanced_detector_loss(o2["score"],t2,m2))
    conf=.5*(balanced_detector_loss(o1["confidence"],t1,m1)+
             balanced_detector_loss(o2["confidence"],t2,m2))
    desc=descriptor_loss(o1["desc"],o2["desc"],H,image_shape,args.desc_points,args.temperature)
    s1,s2=o1["score"],o2["score"]
    n1,n2=differentiable_nms(s1,args.dnms_temperature),differentiable_nms(s2,args.dnms_temperature)
    geom=homography_consistency(n1,n2,H,image_shape)
    sp1,pk1=response_regularization(s1); sp2,pk2=response_regularization(s2)
    sparse=.5*(sp1+sp2); peak=.5*(pk1+pk2)
    comp=.5*(local_competition_loss(s1,t1)+local_competition_loss(s2,t2))
    dnms=.5*((s1-n1).abs().mean()+(s2-n2).abs().mean())
    total=(det+args.desc_weight*desc+args.conf_weight*conf+args.geom_weight*geom+
           args.sparse_weight*sparse+args.peak_weight*peak+
           args.competition_weight*comp+args.dnms_weight*dnms)
    return total,{"det":det,"desc":desc,"conf":conf,"geom":geom,"sparse":sparse,
                  "peak":peak,"comp":comp,"dnms":dnms,
                  "positives":(t1.sum()+t2.sum())/(2*t1.shape[0])}
