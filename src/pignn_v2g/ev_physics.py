import torch

def battery_soc_step(soc,p_charge_grid_kw,p_discharge_grid_kw,dt_h,capacity_kwh,eta_charge=.908,eta_discharge=.90):
    if capacity_kwh<=0 or dt_h<0: raise ValueError('capacity must be positive and dt nonnegative')
    if torch.any(p_charge_grid_kw<0) or torch.any(p_discharge_grid_kw<0): raise ValueError('powers are nonnegative magnitudes')
    return soc+(p_charge_grid_kw*eta_charge-p_discharge_grid_kw/eta_discharge)*dt_h/capacity_kwh

def ev_power_bounds(availability,eligible,pch_max_kw,pdis_max_kw,dt_fraction=1.0):
    a=torch.as_tensor(availability,dtype=torch.float32)*torch.as_tensor(dt_fraction,dtype=torch.float32)
    e=torch.as_tensor(eligible,dtype=torch.float32)
    return a*pch_max_kw,a*e*pdis_max_kw

def exclusivity_residual(pch,pdis): return torch.relu(pch)*torch.relu(pdis)

def departure_energy_required(soc,target,capacity,eta_charge=1.0):
    return torch.clamp((target-soc)*capacity/min(eta_charge,1.0),min=0)
