import torch
from .verified_equations import eq21_revenue,eq28_objective

def ev_revenue_eq21(p_sell,pdis_grid,p_buy,pch_grid,incentive,battery_cost,dt_h):
    return eq21_revenue(p_sell,pdis_grid,p_buy,pch_grid,incentive,battery_cost,dt_h)

def ev_gross_benefit(p_sell,pdis,p_buy,pch,incentive,dt_h): return (p_sell*pdis-p_buy*pch+incentive)*dt_h

def objective_eq28(costs,revenues,weights,physics_loss):
    # J = a1*Cgrid+a2*Cgen+a3*Otr+a4*CCO2+a5*Cbat-a6*REV-a7*Uren-a8*Ffair+a9*LPI-GNN
    alpha=[weights[k] for k in ('grid','generation','overload','carbon','battery','ev_revenue','renewable','fairness','physics')]
    return eq28_objective(alpha,costs['grid'],costs['generation'],costs['overload'],costs['carbon'],costs['battery'],revenues['ev'],revenues['renewable'],revenues['fairness'],physics_loss)

def wear_once_objective(costs,revenues,weights,physics_loss):
    # Separate candidate accounting: use gross EV benefit if battery cost is explicit in system costs.
    c=dict(costs); r=dict(revenues); c['battery']=torch.zeros_like(torch.as_tensor(c['battery']))
    return objective_eq28(c,r,weights,physics_loss)
