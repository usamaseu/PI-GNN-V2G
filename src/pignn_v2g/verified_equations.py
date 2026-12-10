"""Numerical forms transcribed from the visually rendered submitted manuscript pages."""
import torch

def ev_power_bounds(pch,pdis,z,pch_max,pdis_max):
    return torch.relu(pch), torch.relu(pdis), z*pch_max, z*pdis_max

def net_ev_power(pch,pdis): return pch-pdis

def soc_update(soc,pch,pdis,dt,batt_kwh,eta_ch,eta_dis):
    return soc+eta_ch*pch*dt/batt_kwh-pdis*dt/(eta_dis*batt_kwh)

def feeder_load(base,ev_to_feeder,pch,pdis,renewable):
    return base+ev_to_feeder@pch-ev_to_feeder@pdis-renewable

def transformer_overload(load,capacity): return torch.relu(load-capacity)

def violation_ratio(load,capacity): return (load>capacity).to(load.dtype).mean()

def balance_residual(pgrid,pren,pgen,pdis,pbase,pch,ploss):
    return pgrid+pren+pgen+pdis.sum()-pbase-pch.sum()-ploss

def resistive_loss(current,resistance): return (resistance*current.square()).sum()

def carbon_emission(pgen,grid_power,grid_intensity,generator_intensity,dt):
    return (generator_intensity*pgen).sum()*dt+grid_intensity*grid_power*dt

def total_carbon_emission(interval_emissions): return interval_emissions.sum()

def carbon_cost(carbon_price,emissions): return carbon_price*emissions

def eq21_revenue(p_sell,pdis,p_buy,pch,incentive,c_bat,dt):
    # Literal PDF Eq.21: Δt multiplies energy terms only; I_i and C_bat_i are already interval quantities.
    return (p_sell*pdis-p_buy*pch)*dt+incentive-c_bat

def eq22_degradation_cost(c_rep,batt_kwh,delta_soh): return c_rep*batt_kwh*delta_soh

def eq23_total_soh_loss(cycle_loss,calendar_loss): return cycle_loss+calendar_loss

def eq24_cycle_literal(k1,dod,beta,k2,temp,tref,pdis,batt_kwh,dt):
    return k1*dod.pow(beta)*torch.exp(k2*(temp-tref))*pdis*dt/batt_kwh

def eq24_cycle_battery_side(k1,dod,beta,k2,temp,tref,pdis_grid,eta_dis,batt_kwh,dt):
    return eq24_cycle_literal(k1,dod,beta,k2,temp,tref,pdis_grid/eta_dis,batt_kwh,dt)

def eq25_calendar(k3,k4,temp,tref,dt): return k3*torch.exp(k4*(temp-tref))*dt

def eq26_incentive(overload,capacity,peak,valley,curtailment,renewable,grid_ci,rho_max,beta,eps=1e-8):
    return beta[0]*overload/capacity+beta[1]*(peak-valley)/peak.clamp_min(eps)+beta[2]*curtailment/(renewable+eps)+beta[3]*grid_ci/rho_max

def eq27_jain(revenue): return revenue.sum().square()/(revenue.numel()*revenue.square().sum()).clamp_min(1e-12)

def eq28_objective(alpha,c_grid,c_gen,o_tr,c_co2,c_bat,r_ev,u_ren,f_fair,l_pi):
    return alpha[0]*c_grid+alpha[1]*c_gen+alpha[2]*o_tr+alpha[3]*c_co2+alpha[4]*c_bat-alpha[5]*r_ev-alpha[6]*u_ren-alpha[7]*f_fair+alpha[8]*l_pi

def eq37_soc_violation(soc,soc_min,soc_max): return (torch.relu(soc_min-soc)+torch.relu(soc-soc_max)).sum()

def eq38_transformer_violation(load,capacity): return (torch.relu(load-capacity)/capacity).sum()

def eq39_power_balance_violation(supply,demand,loss): return torch.abs(supply-demand-loss)

def eq40_ev_power_violation(pch,pdis,pch_max,pdis_max): return (torch.relu(pch-pch_max)+torch.relu(pdis-pdis_max)).sum()

def eq50_grid_stress(overload,capacity,load,peak,valley,peak_system,omega):
    return omega[0]*overload/capacity+omega[1]*load/capacity+omega[2]*(peak-valley)/peak_system.clamp_min(1e-12)

def eq51_renewable_curtailment(available,used,eps=1e-8): return (available-used)/(available+eps)

def eq52_carbon_stress(grid_ci,rho_max): return grid_ci/rho_max

def eq53_unconstrained_incentive(base,beta,s_grid,r_c,c_s,gamma):
    return base*(beta[0]*s_grid+beta[1]*r_c+beta[2]*c_s+beta[3]*gamma)

def eq55_budget_scale(unconstrained,budget,eps=1e-12):
    # Literal Eq.55 scaling. Eq.54 requires the budget bound; caller must invoke when allocation total exceeds budget.
    total=unconstrained.sum()
    if total<=eps: return torch.zeros_like(unconstrained)
    return budget/total*unconstrained

def eq56_flexibility(z,soc,soc_min,soc_max,t_depart,t_now,horizon):
    return z*(soc-soc_min)/(soc_max-soc_min)*(t_depart-t_now)/horizon
