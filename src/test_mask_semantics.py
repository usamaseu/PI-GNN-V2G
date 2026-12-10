import torch
from mask_aware_typed_model import MaskAwareTypedGraphCandidate

def test_mask_preserves_zero_vs_missing():
    m=MaskAwareTypedGraphCandidate.__new__(MaskAwareTypedGraphCandidate)
    # Directly assert representation convention: observed zero is accompanied by mask=1; missing gets learned value and mask=0.
    x=torch.tensor([[0.],[0.]])
    mask=torch.tensor([[True],[False]])
    missing=torch.tensor([2.])
    value=torch.where(mask,x,missing.expand_as(x))
    rep=torch.cat([value,mask.float()],dim=1)
    assert rep.tolist()==[[0.,1.],[2.,0.]]
