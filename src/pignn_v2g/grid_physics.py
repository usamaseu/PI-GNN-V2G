import torch

def power_balance_residual(p_grid,p_renewable,p_generation,p_discharge,p_base,p_charge,p_loss):
    return p_grid+p_renewable+p_generation+p_discharge-p_base-p_charge-p_loss

def transformer_overload(p_kw,q_kvar,rating_kva):
    s=torch.sqrt(p_kw.square()+q_kvar.square()); return s,torch.relu(s-rating_kva)

def voltage_free_loss_proxy(current_a,resistance_ohm): return current_a.square()*resistance_ohm

def carbon_emissions(power_mw,carbon_kg_per_mwh,dt_h): return power_mw*carbon_kg_per_mwh*dt_h
