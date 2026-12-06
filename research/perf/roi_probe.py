"""Measure per-image ROI guidance derivatives against two independent singleton calculations."""
import torch
from laion_pipeline.train import embedding_of
from optimize import higher_features, roi_responses

def audit(backbone, head, indices, image):
    x=image.detach().requires_grad_(True)
    y=roi_responses(head,higher_features(backbone,x),indices)
    got=torch.autograd.grad(-y.sum(),x)[0]
    rs=[]
    grads=[]
    for sample in x.detach().split(1):
        sample=sample.requires_grad_(True)
        z=embedding_of(backbone,sample)
        pred=head.forward_higher(z,z,z,['1'])
        score=pred[0,indices].mean()
        grads.append(torch.autograd.grad(-score,sample)[0])
        rs.append(score.detach())
    expected=torch.cat(grads).flatten(1)
    g=got.flatten(1)
    norms=expected.norm(dim=1)
    cosine=torch.nn.functional.cosine_similarity(g,expected,dim=1)
    relative=(g-expected).norm(dim=1)/norms.clamp_min(1e-12)
    response_error=(y.detach()-torch.stack(rs)).abs()
    valid=bool((torch.isfinite(g).all() & torch.isfinite(relative).all() & (norms>0).all()
                & (cosine>=.9999).all() & (relative<=.005).all() & (response_error<=1e-4).all()).item())
    return dict(passed=valid,worst_relative_l2=float(relative.max()),min_cosine=float(cosine.min()),
                max_response_abs=float(response_error.max()),min_gradient_norm=float(norms.min()))
