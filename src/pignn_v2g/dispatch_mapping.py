"""Candidate interface for cluster output disaggregation; not a final dispatch policy."""
import torch

def proportional_cluster_power(cluster_power,available_power,eligible=None):
    """Split signed cluster power in proportion to individual feasible nameplate limits.

    This preserves sum(power) where total feasible limit is sufficient. Any unmet
    cluster request is returned explicitly; SOC/departure/network constraints still
    require the subsequent coupled feasibility solver.
    """
    lim=torch.clamp(available_power,min=0)
    if eligible is not None: lim=lim*torch.as_tensor(eligible,device=lim.device,dtype=lim.dtype)
    total=lim.sum()
    request=torch.as_tensor(cluster_power,device=lim.device,dtype=lim.dtype)
    served=torch.sign(request)*torch.minimum(torch.abs(request),total)
    indiv=torch.where(total>0,served*lim/total.clamp_min(1e-12),torch.zeros_like(lim))
    unserved=request-served
    return indiv,unserved
