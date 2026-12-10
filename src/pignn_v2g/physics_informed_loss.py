import torch
from .verified_equations import eq28_objective,eq37_soc_violation,eq38_transformer_violation,eq39_power_balance_violation,eq40_ev_power_violation

def physics_residuals(pch,pdis,soc_next,soc_pred_next,p_balance,transformer_overload,departure_shortfall,budget_excess):
    return {'soc':soc_next-soc_pred_next,'power_balance':p_balance,'transformer':torch.relu(transformer_overload),'departure':torch.relu(departure_shortfall),'incentive_budget':torch.relu(budget_excess)}

def weighted_physics_loss(residuals,weights):
    missing=set(residuals)-set(weights)
    if missing: raise KeyError(f'Missing physics-loss weights: {sorted(missing)}')
    return sum(weights[k]*v.square().mean() for k,v in residuals.items())

def equation47_total(data_prediction_loss,psi_soc,psi_tr,psi_pb,psi_ev,psi_inc,lambdas):
    return data_prediction_loss+lambdas['SOC']*psi_soc+lambdas['TR']*psi_tr+lambdas['PB']*psi_pb+lambdas['EV']*psi_ev+lambdas['INC']*psi_inc

def manuscript_physics_residuals(soc,soc_min,soc_max,transformer_load,transformer_capacity,p_supply,p_demand,p_loss,pch,pdis,pch_max,pdis_max):
    soc_r=eq37_soc_violation(soc,soc_min,soc_max)
    tr_r=eq38_transformer_violation(transformer_load,transformer_capacity)
    pb_r=eq39_power_balance_violation(p_supply,p_demand,p_loss)
    ev_r=eq40_ev_power_violation(pch,pdis,pch_max,pdis_max)
    return {'SOC':soc_r,'TR':tr_r,'PB':pb_r,'EV':ev_r}
