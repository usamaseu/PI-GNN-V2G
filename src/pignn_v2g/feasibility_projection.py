import torch

def project_individual_power(pch,pdis,availability,eligible,pch_max,pdis_max):
    """Hard box/exclusivity candidate; does not guarantee feeder/network feasibility."""
    a=torch.as_tensor(availability,device=pch.device,dtype=pch.dtype); e=torch.as_tensor(eligible,device=pch.device,dtype=pch.dtype)
    c=torch.clamp(pch,min=0); d=torch.clamp(pdis,min=0)
    c=torch.minimum(c,a*pch_max); d=torch.minimum(d,a*e*pdis_max)
    choose_c=c>=d
    return torch.where(choose_c,c,torch.zeros_like(c)),torch.where(choose_c,torch.zeros_like(d),d)

def project_soc_step(soc,pch,pdis,dt,capacity,eta_c,eta_d,soc_min,soc_max):
    next_soc=soc+(pch*eta_c-pdis/eta_d)*dt/capacity
    return torch.clamp(next_soc,soc_min,soc_max),next_soc
