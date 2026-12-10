"""Algorithm 1 execution interfaces. Projection and operating choices are labeled reconstruction candidates."""
from dataclasses import dataclass
import numpy as np
import torch
from .verified_equations import eq21_revenue,eq24_cycle_literal,eq25_calendar,eq26_incentive,eq27_jain,eq50_grid_stress,eq51_renewable_curtailment,eq52_carbon_stress,eq53_unconstrained_incentive,eq55_budget_scale,eq56_flexibility
from .coupled_projection import project_shared_transformers

@dataclass
class IndividualEVState:
    soc: np.ndarray
    discharged_grid_kwh_today: np.ndarray
    soh_loss: np.ndarray

def run_dispatch_interval(model_out,ev_context,grid_context,state,configuration,solver_options=None):
    """Run individual allocation -> coupled projection -> state/economic update.

    Required arrays are supplied by caller from current information only. The function
    does not create sessions or future SOC. It returns projection violations and retains
    unserved demand separately. The SLSQP projection is a reconstructed candidate.
    """
    cfg=configuration['battery']; co=cfg['coefficients']; e=ev_context; g=grid_context
    cl=np.asarray(e['cluster_index'],int); n=len(cl); K=int(np.max(cl))+1
    z=np.asarray(e['available_interval_fraction'],float); elig=np.asarray(e['v2g_eligible'],bool)
    ch_cluster=np.asarray(model_out['p_charge_cluster_kw'],float); dis_cluster=np.asarray(model_out['p_discharge_cluster_kw'],float)
    ch_raw=np.zeros(n); dis_raw=np.zeros(n)
    for k in range(K):
        ix=np.flatnonzero(cl==k); ch_l=z[ix]*np.asarray(e['p_charge_max_kw'])[ix]; dis_l=z[ix]*elig[ix]*np.asarray(e['p_discharge_max_kw'])[ix]
        if ch_l.sum()>0: ch_raw[ix]=ch_cluster[k]*ch_l/ch_l.sum()
        if dis_l.sum()>0: dis_raw[ix]=dis_cluster[k]*dis_l/dis_l.sum()
    projection=project_shared_transformers(ch_raw,dis_raw,z,elig,np.asarray(e['capacity_kwh']),state.soc,.25,np.asarray(e['p_charge_max_kw']),np.asarray(e['p_discharge_max_kw']),cfg['efficiency']['charge'],cfg['efficiency']['discharge'],cfg['soc']['minimum'],cfg['soc']['maximum'],np.asarray(e['departure_soc_required']),np.asarray(e['daily_grid_discharge_limit_kwh'])-state.discharged_grid_kwh_today,np.asarray(e['transformer_index']),g['transformer_capacity_kw'],base_load_kw=g['transformer_base_load_kw'],renewable_kw=g.get('transformer_renewable_kw'),grid_limit_kw=g.get('grid_exchange_limit_kw'),generation_kw=g.get('generation_kw'),loss_kw=g.get('loss_kw'),incentive_rate_usd_per_kwh=e.get('incentive_rate_usd_per_kwh'),incentive_budget=g.get('incentive_budget_usd',np.inf),**(solver_options or {}))
    pch=projection['p_charge']; pdis=projection['p_discharge']; dt=.25
    # Eq.26/50-56 calculate incentive signals; only dispatched V2G energy receives payout.
    sf=eq50_grid_stress(torch.as_tensor(g['transformer_overload_kw']),torch.as_tensor(g['transformer_capacity_kw']),torch.as_tensor(g['transformer_load_kw']),torch.as_tensor(g['peak_kw']),torch.as_tensor(g['valley_kw']),torch.as_tensor(g['system_peak_kw']),g['stress_weights'])
    rc=eq51_renewable_curtailment(torch.as_tensor(g['renewable_available_kw']),torch.as_tensor(g['renewable_used_kw']))
    cs=eq52_carbon_stress(torch.as_tensor(g['grid_carbon_intensity']),g['rho_max'])
    gamma=eq56_flexibility(torch.as_tensor(z),torch.as_tensor(state.soc),cfg['soc']['minimum'],cfg['soc']['maximum'],torch.as_tensor(e['departure_time_h']),torch.as_tensor(e['current_time_h']),g['horizon_hours'])
    raw=eq53_unconstrained_incentive(g['base_incentive_usd'],g['incentive_coefficients'],sf,rc,cs,gamma)
    raw=torch.as_tensor(raw)
    if raw.ndim and raw.numel()!=n: raw=raw[torch.as_tensor(e['transformer_index'],dtype=torch.long)]
    raw=raw.expand(n).clone()*torch.as_tensor(pdis>0)
    budget=float(g['incentive_budget_usd']); pay=eq55_budget_scale(raw,torch.tensor(budget)) if raw.sum()>budget else raw
    # Recompute realized aging from projected battery-side/ledger convention; raw network output is not counted.
    temp=np.asarray(e['temperature_c']); cap=np.asarray(e['capacity_kwh']); dod=np.asarray(e['dod_fraction']); td=np.asarray(e['elapsed_calendar_hours'])
    cycle=eq24_cycle_literal(co['k1'],torch.as_tensor(dod),co['beta'],co['k2_per_C'],torch.as_tensor(temp),co['T_ref_C'],torch.as_tensor(pdis/cfg['efficiency']['discharge']),torch.as_tensor(cap),dt)
    calendar=eq25_calendar(co['k3_fractional_SOH_per_hour'],co['k4_per_C'],torch.as_tensor(temp),co['T_ref_C'],torch.as_tensor(td))
    wear=(cycle+calendar).numpy(); cost=cfg['battery_manufacturing_cost_proxy_USD_per_kWh']*cap*wear
    soc_next=state.soc+(cfg['efficiency']['charge']*pch*dt-pdis*dt/cfg['efficiency']['discharge'])/cap
    revenue=eq21_revenue(torch.as_tensor(e['sell_price_usd_per_kwh']),torch.as_tensor(pdis),torch.as_tensor(e['buy_price_usd_per_kwh']),torch.as_tensor(pch),pay.numpy(),cost,dt).numpy()
    updated=IndividualEVState(soc_next,state.discharged_grid_kwh_today+pdis*dt,state.soh_loss+wear)
    return {'p_charge_grid_kw':pch,'p_discharge_grid_kw':pdis,'projection':projection,'incentive_payment_usd':pay.numpy(),'cycle_soh_loss':cycle.numpy(),'calendar_soh_loss':calendar.numpy(),'degradation_cost_usd':cost,'ev_revenue_usd':revenue,'state_next':updated,'unserved_requested_energy_kwh':np.asarray(e.get('unserved_requested_energy_kwh',np.zeros(n)))}
