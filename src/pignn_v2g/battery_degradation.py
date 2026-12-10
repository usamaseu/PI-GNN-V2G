import torch

def cycle_soh_loss_literal(k1,dod,beta,k2,temp_c,tref_c,pdis_kw,battery_kwh,dt_h):
    """Literal Eq24 form: k1*DoD^beta*exp(k2*(T-Tref))*Pdis*dt/B."""
    if battery_kwh<=0: raise ValueError('battery energy capacity must be positive')
    if torch.any(pdis_kw<0) or torch.any(dod<0): raise ValueError('DoD and discharge power must be nonnegative')
    return k1*dod.pow(beta)*torch.exp(k2*(temp_c-tref_c))*pdis_kw*dt_h/battery_kwh

def cycle_soh_loss_battery_side(k1,dod,beta,k2,temp_c,tref_c,pdis_grid_kw,eta_dis,battery_kwh,dt_h):
    if not 0<eta_dis<=1: raise ValueError('eta_dis must be in (0,1]')
    return cycle_soh_loss_literal(k1,dod,beta,k2,temp_c,tref_c,pdis_grid_kw/eta_dis,battery_kwh,dt_h)

def calendar_soh_loss(k3,k4,temp_c,tref_c,dt_h):
    if k3<0 or dt_h<0: raise ValueError('k3 and elapsed time must be nonnegative')
    return k3*torch.exp(k4*(temp_c-tref_c))*dt_h

def degradation_cost(replacement_usd_per_kwh,capacity_kwh,soh_loss_fraction):
    return replacement_usd_per_kwh*capacity_kwh*soh_loss_fraction

def accumulate_soh_loss(losses): return torch.cumsum(losses,dim=-1)
