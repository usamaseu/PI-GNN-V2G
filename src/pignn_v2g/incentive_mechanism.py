import torch
from .verified_equations import eq26_incentive,eq50_grid_stress,eq51_renewable_curtailment,eq52_carbon_stress,eq53_unconstrained_incentive,eq55_budget_scale,eq56_flexibility

def adaptive_incentive(beta,overload,peak_valley,curtailment,carbon_intensity,epsilon=1e-8):
    # Kept for compatibility. New code should call the explicit eq26 function.
    return beta[0]*overload+beta[1]*peak_valley+beta[2]*curtailment+beta[3]*carbon_intensity

def allocate_budget(unconstrained,budget):
    total=unconstrained.sum()
    return eq55_budget_scale(unconstrained,budget) if total>budget else unconstrained

def allocate_budget(unconstrained,budget):
    u=torch.clamp(unconstrained,min=0); total=u.sum()
    return torch.where(total>0,u*(budget/total.clamp_min(1e-12)),torch.zeros_like(u))

def flexibility(z,soc,soc_min,soc_max,t_departure,t_now):
    time=torch.clamp(t_departure-t_now,min=0)
    return z*torch.clamp((soc-soc_min)/(soc_max-soc_min),0,1)*time
