"""Point 26 corrected copy of the graph-connected exploratory objective.

The only source change is integrating interval-average aggregate powers over dt; original formulas remain unchanged.

The module evaluates the nine Equation 28 terms from physically-scaled graph
predictions. Inputs needing a reconstruction assumption are explicit. Sparse
network flow is provided by the caller as a differentiable callback; no gradient
is claimed through the SciPy projection solver.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Mapping, Any
import torch
from torch import nn
from torch.nn import functional as F

OBJECTIVE_ORDER=("grid_loss","generation_cost","transformer_overload","carbon",
                 "battery_degradation","EV_revenue","renewables","fairness","physics")
OBJECTIVE_SIGN={"grid_loss":1.,"generation_cost":1.,"transformer_overload":1.,"carbon":1.,
                "battery_degradation":1.,"EV_revenue":-1.,"renewables":-1.,"fairness":-1.,"physics":1.}

class IntegratedPIGNNObjective(nn.Module):
    """Single-interval differentiable Eq.28 candidate with per-term evidence.

    `physical` tensors are all current-time or known exogenous inputs. The model
    supplies raw cluster outputs; Equation 44/45 scaling is applied here. A
    ``network_evaluator`` callback receives bus injections after the explicitly
    labeled system-aggregated renewable curtailment candidate and returns the
    existing differentiable native-network solver quantities.
    """
    def __init__(self, objective_weights: Mapping[str,float], physics_weights: Mapping[str,float],
                 scales: Mapping[str,float], incentive_beta=(.35,.25,.20,.20),
                 incentive_omega=(1/3,1/3,1/3), base_incentive=.05,
                 incentive_cap=.15, daily_budget=2500., export_price=.15,
                 replacement_cost=139., k1=.00061238688829085,
                 dod_beta=.2746968158151424, k2=.035, k3=1.136695e-6,
                 k4=.035, temp_c=30., tref_c=30., eta_charge=.908,
                 eta_discharge=.90, dt_h=.25):
        super().__init__()
        if set(OBJECTIVE_ORDER)-set(objective_weights):
            raise ValueError("Objective weights must define all nine terms in Equation 28 order")
        if abs(sum(float(objective_weights[k]) for k in OBJECTIVE_ORDER)-1.)>1e-8:
            raise ValueError("Development objective weights must sum to one")
        expected_physics={"SOC":.15,"power_balance":.20,"transformer":.25,
                          "departure_SOC":.20,"EV_power":.15,"incentive_budget":.05}
        if set(physics_weights)!=set(expected_physics): raise ValueError("Six physics weights required")
        if abs(sum(float(v) for v in physics_weights.values())-1.)>1e-8: raise ValueError("Physics weights must sum to one")
        if abs(sum(incentive_beta)-1.)>1e-8: raise ValueError("Exploratory Eq.53 beta weights must sum to one")
        if abs(sum(incentive_omega)-1.)>1e-8: raise ValueError("Exploratory Eq.50 omega weights must sum to one")
        if not 0<eta_charge<=1 or not 0<eta_discharge<=1 or dt_h<=0: raise ValueError("Invalid efficiency or time step")
        missing=set(OBJECTIVE_ORDER)-set(scales)
        if missing: raise ValueError(f"Missing normalization scales: {sorted(missing)}")
        if any(float(scales[k])<=0 for k in OBJECTIVE_ORDER if k!="renewables"):
            raise ValueError("All non-renewable objective scales must be positive")
        self.objective_weights=dict(objective_weights);self.physics_weights=dict(physics_weights)
        self.scales=dict(scales);self.incentive_beta=tuple(float(x) for x in incentive_beta)
        self.incentive_omega=tuple(float(x) for x in incentive_omega)
        self.base_incentive=float(base_incentive);self.incentive_cap=float(incentive_cap)
        self.daily_budget=float(daily_budget);self.export_price=float(export_price)
        self.replacement_cost=float(replacement_cost);self.k1=float(k1);self.dod_beta=float(dod_beta)
        self.k2=float(k2);self.k3=float(k3);self.k4=float(k4);self.temp_c=float(temp_c);self.tref_c=float(tref_c)
        self.eta_charge=float(eta_charge);self.eta_discharge=float(eta_discharge);self.dt_h=float(dt_h)

    @staticmethod
    def scale_outputs(raw_ev, charge_capacity_kw, discharge_capacity_kw, connected, v2g_eligible):
        if raw_ev.ndim!=2 or raw_ev.shape[-1]!=2: raise ValueError("Expected [cluster, 2] raw EV head")
        z=connected.to(raw_ev.dtype)
        pch=z*charge_capacity_kw.to(raw_ev.dtype)*torch.sigmoid(raw_ev[:,0])
        zdis=(connected & v2g_eligible).to(raw_ev.dtype)
        pdis=zdis*discharge_capacity_kw.to(raw_ev.dtype)*torch.sigmoid(raw_ev[:,1])
        return pch,pdis

    def forward(self, predictions: Mapping[str,torch.Tensor], physical: Mapping[str,Any]):
        need={"charge_capacity_kw","discharge_capacity_kw","connected","v2g_eligible","capacity_kwh","calendar_capacity_kwh",
              "soc","soc_min","soc_max","overlap_h","remaining_connection_h","departure_mask",
              "departure_target_soc","cluster_transformer_index","transformer_base_p_kw",
              "transformer_base_q_kvar","transformer_rating_kva","base_demand_mw",
              "renewable_available_mw","carbon_intensity_t_per_mwh","carbon_max_t_per_mwh",
              "wholesale_price_usd_kwh","retail_price_usd_kwh","reference_charge_kw",
              "registered_ev_count","network_evaluator","system_peak_kw","system_valley_kw",
              "peak_system_kw","budget_remaining_usd"}
        missing=need-set(physical)
        if missing: raise KeyError(f"Missing physical inputs (not replaced with zeros): {sorted(missing)}")
        raw=predictions["ev_raw"]
        if "incentive_raw" not in predictions: raise KeyError("Equation 43 incentive head output is required")
        pch,pdis=self.scale_outputs(raw,physical["charge_capacity_kw"],physical["discharge_capacity_kw"],
                                    physical["connected"].bool(),physical["v2g_eligible"].bool())
        cap=physical["capacity_kwh"].to(raw.dtype).clamp_min(1e-8)
        soc=physical["soc"].to(raw.dtype);smin=physical["soc_min"].to(raw.dtype);smax=physical["soc_max"].to(raw.dtype)
        dt=self.dt_h
        # Point 26 correction: pch/pdis are cluster interval-average kW.
        # Their capacities were built as sum(P_i * overlap_i) / dt, so exact
        # overlap is already included. Multiplying by mean overlap again
        # undercounts partial-session battery energy and breaks Eq. 8 gradients.
        # Keep the source overlap input for provenance, but integrate P_avg*dt.
        overlap=physical["overlap_h"].to(raw.dtype).clamp(0,dt)
        soc_next=soc+self.eta_charge*pch*dt/cap-pdis*dt/(self.eta_discharge*cap)
        net_charge_kw=pch-pdis

        # Renewable controls are an explicitly exploratory aggregate candidate:
        # use at most available native profile and at most contemporaneous system load.
        # No historical curtailment measurement is implied.
        avail=torch.as_tensor(physical["renewable_available_mw"],dtype=raw.dtype,device=raw.device).reshape(())
        base_demand=torch.as_tensor(physical["base_demand_mw"],dtype=raw.dtype,device=raw.device).reshape(())
        ev_net_mw=net_charge_kw.sum()/1000.
        renew_mask=avail>0
        renew_used=torch.minimum(avail.clamp_min(0),torch.relu(base_demand+ev_net_mw))
        renew_curt=(avail-renew_used).clamp_min(0)
        flow=physical["network_evaluator"](net_charge_kw,renew_used)
        loss_mw=flow["total_loss_mw"]
        grid_mw=flow["grid_import_mw"]
        loss_mwh=loss_mw*dt
        # Equation 28 generation cost uses the existing external-supply cost input;
        # signed wholesale prices and import/export are retained.
        wholesale=torch.as_tensor(physical["wholesale_price_usd_kwh"],dtype=raw.dtype,device=raw.device).reshape(())
        supply_cost=grid_mw*1000.*dt*wholesale
        ci=torch.as_tensor(physical["carbon_intensity_t_per_mwh"],dtype=raw.dtype,device=raw.device).reshape(())
        carbon_cost=grid_mw.clamp_min(0)*dt*ci*50.

        ti=physical["cluster_transformer_index"].long()
        if "transformer_apparent_kva" in flow:
            rating=physical["network_transformer_rating_kva"].to(raw.dtype).clamp_min(1e-6)
            network_ti=physical.get("network_transformer_index",ti).long()
            apparent=flow["transformer_apparent_kva"].to(raw.dtype)
            tr_load=apparent[network_ti]
            tr_rating=rating[network_ti]
            overload_ratio=torch.relu(apparent-rating)/rating
        else:
            tp=physical["transformer_base_p_kw"].to(raw.dtype)+torch.zeros_like(physical["transformer_base_p_kw"],dtype=raw.dtype).index_add(0,ti,net_charge_kw)
            tq=physical["transformer_base_q_kvar"].to(raw.dtype)
            rating=physical["transformer_rating_kva"].to(raw.dtype).clamp_min(1e-6)
            apparent=torch.sqrt(tp.square()+tq.square()+1e-12)
            tr_load=apparent[ti];tr_rating=rating[ti]
            overload_ratio=torch.relu(apparent-rating)/rating
        tr_overload=overload_ratio.square().sum()

        # Equation 24 literal manuscript grid-side discharge power is preserved.
        dod=((smax-soc)/(smax-smin).clamp_min(1e-8)).clamp(0,1)
        # The same interval-average power boundary applies to cycling Eq. 24.
        cycle_soh=self.k1*dod.pow(self.dod_beta)*torch.exp(torch.as_tensor(self.k2*(self.temp_c-self.tref_c),dtype=raw.dtype,device=raw.device))*pdis*dt/cap
        calendar_soh=torch.full_like(cycle_soh,self.k3*torch.exp(torch.tensor(self.k4*(self.temp_c-self.tref_c),dtype=raw.dtype,device=raw.device)).item()*dt)
        cycle_cost_i=self.replacement_cost*cap*cycle_soh
        calendar_capacity=physical["calendar_capacity_kwh"].to(raw.dtype)
        calendar_cost_i=self.replacement_cost*calendar_capacity*calendar_soh
        deg_cost_i=cycle_cost_i+calendar_cost_i
        degradation_cost=deg_cost_i.sum()

        # Equations 50-56. Eq.50 omega has no manuscript numerical value;
        # equal thirds is an explicit exploratory setting. Eq.53 beta order is
        # [grid stress, renewable curtailment, carbon stress, flexibility].
        peak=torch.as_tensor(physical["system_peak_kw"],dtype=raw.dtype,device=raw.device).reshape(()).clamp_min(1e-8)
        valley=torch.as_tensor(physical["system_valley_kw"],dtype=raw.dtype,device=raw.device).reshape(())
        peak_system=torch.as_tensor(physical["peak_system_kw"],dtype=raw.dtype,device=raw.device).reshape(()).clamp_min(1e-8)
        tr_cap=tr_rating
        of=torch.relu(tr_load-tr_cap)
        sf=(self.incentive_omega[0]*of/tr_cap+self.incentive_omega[1]*tr_load/tr_cap+
            self.incentive_omega[2]*(peak-valley)/peak_system)
        cmax=torch.as_tensor(physical["carbon_max_t_per_mwh"],dtype=raw.dtype,device=raw.device).reshape(()).clamp_min(1e-8)
        carbon_stress=(ci/cmax).expand_as(soc)
        rem=physical["remaining_connection_h"].to(raw.dtype).clamp(0,24)
        gamma=physical["v2g_eligible"].to(raw.dtype)*(soc-smin)/(smax-smin).clamp_min(1e-8)*(rem/24.)
        gamma=gamma.clamp_min(0)
        beta=torch.as_tensor(self.incentive_beta,dtype=raw.dtype,device=raw.device)
        signal=torch.stack([sf,torch.ones_like(soc)*(renew_curt/(avail+1e-8)) if bool(renew_mask.item()) else torch.zeros_like(soc),carbon_stress,gamma],dim=-1)
        applicable=torch.ones_like(signal,dtype=torch.bool);applicable[:,1]=bool(renew_mask.item())
        bw=beta[None,:]*applicable.to(raw.dtype);bw=bw/bw.sum(-1,keepdim=True).clamp_min(1e-8)
        signal_target_rate=(self.base_incentive*(signal*bw).sum(-1)).clamp(0,self.incentive_cap)
        # Equation 43 neural incentive estimate is bounded to the documented
        # development cap; its fit to the Equation 53 signal target is a
        # differentiable incentive residual, not a recovered source scaling.
        incentive_rate=self.incentive_cap*torch.sigmoid(predictions["incentive_raw"].to(raw.dtype))
        pay_unscaled=incentive_rate*pdis*dt
        remaining_budget=torch.as_tensor(physical["budget_remaining_usd"],dtype=raw.dtype,device=raw.device).reshape(()).clamp_min(0)
        total_unscaled=pay_unscaled.sum()
        budget_scale=torch.minimum(torch.ones_like(total_unscaled),remaining_budget/total_unscaled.clamp_min(1e-12))
        incentive_payment=pay_unscaled*budget_scale

        retail=torch.as_tensor(physical["retail_price_usd_kwh"],dtype=raw.dtype,device=raw.device).reshape(())
        refcharge=physical["reference_charge_kw"].to(raw.dtype)
        # Incremental Eq.21 economic benefit vs matched no-V2G reference.
        ref_cost=retail*refcharge*dt
        candidate_retail=retail*pch*dt
        export=self.export_price*pdis*dt
        # Matched reference has the same elapsed calendar exposure, so only
        # incremental cycling wear enters the counterfactual EV benefit.
        ev_benefit=ref_cost-candidate_retail+export+incentive_payment-cycle_cost_i
        ev_revenue=ev_benefit.sum()
        # Eq.27 is evaluated on signed per-EV benefit. Cluster benefit is
        # evenly assigned to registered cluster members as a transparent
        # aggregation candidate, not an individual fairness guarantee.
        counts=physical["registered_ev_count"].to(raw.dtype).clamp_min(1)
        per_ev=(ev_benefit/counts)
        fairness_num=(counts*per_ev).sum().square()
        fairness_den=(counts.sum()*(counts*per_ev.square()).sum()).clamp_min(1e-12)
        fairness=fairness_num/fairness_den
        fairness=torch.where((counts*per_ev.square()).sum()>1e-12,fairness,torch.zeros_like(fairness))

        # Physical residual terms are independently exposed with applicability.
        soc_res=((F.relu(smin-soc_next)+F.relu(soc_next-smax))/(smax-smin).clamp_min(1e-8)).mean()
        tr_res=overload_ratio.mean()
        # This balance is checked against solver slack, actual native renewable
        # utilization, base demand, EV net power, and solver loss.
        balance=(grid_mw+renew_used+ pdis.sum()/1000.-base_demand-pch.sum()/1000.-loss_mw)
        bal_scale=torch.as_tensor(physical["balance_scale_mw"],dtype=raw.dtype,device=raw.device).reshape(()).clamp_min(1e-8)
        pb_res=balance.abs()/bal_scale
        departure_mask=physical["departure_mask"].bool()
        dep_values=F.relu(physical["departure_target_soc"].to(raw.dtype)-soc_next)/(smax-smin).clamp_min(1e-8)
        dep_res=dep_values[departure_mask].mean() if bool(departure_mask.any().item()) else raw.new_zeros(())
        ev_cap=physical["charge_capacity_kw"].to(raw.dtype)+physical["discharge_capacity_kw"].to(raw.dtype)
        ev_limit=(F.relu(pch-physical["charge_capacity_kw"].to(raw.dtype))+F.relu(pdis-physical["discharge_capacity_kw"].to(raw.dtype)))
        exclusivity=torch.minimum(pch,pdis)
        ev_res=(ev_limit+exclusivity).sum()/ev_cap.sum().clamp_min(1e-8)
        incentive_fit=((incentive_rate-signal_target_rate)/max(self.incentive_cap,1e-8)).square()
        eligible_incentive=(physical["connected"].bool() & physical["v2g_eligible"].bool())
        fit_res=incentive_fit[eligible_incentive].mean() if bool(eligible_incentive.any().item()) else raw.new_zeros(())
        ib_res=F.relu(pay_unscaled.sum()-remaining_budget)/remaining_budget.clamp_min(1e-8)+fit_res
        phys_parts={"SOC":soc_res,"transformer":tr_res,"power_balance":pb_res,
                    "departure_SOC":dep_res,"EV_power":ev_res,"incentive_budget":ib_res}
        phys_masks={"SOC":physical["connected"].bool().any(),"transformer":torch.ones((),dtype=torch.bool,device=raw.device),
                    "power_balance":torch.ones((),dtype=torch.bool,device=raw.device),"departure_SOC":departure_mask.any(),
                    "EV_power":physical["connected"].bool().any(),"incentive_budget":torch.ones((),dtype=torch.bool,device=raw.device)}
        pweights=torch.as_tensor([self.physics_weights[k] for k in ("SOC","transformer","power_balance","departure_SOC","EV_power","incentive_budget")],dtype=raw.dtype,device=raw.device)
        pmask=torch.stack([phys_masks[k] for k in ("SOC","transformer","power_balance","departure_SOC","EV_power","incentive_budget")]).to(raw.dtype)
        pw=pweights*pmask;pw=pw/pw.sum().clamp_min(1e-8)
        physics=(torch.stack([phys_parts[k] for k in ("SOC","transformer","power_balance","departure_SOC","EV_power","incentive_budget")])*pw).sum()

        used_energy_mwh=renew_used*dt
        values={"grid_loss":loss_mwh,"generation_cost":supply_cost,"transformer_overload":tr_overload,
                "carbon":carbon_cost,"battery_degradation":degradation_cost,"EV_revenue":ev_revenue,
                "renewables":used_energy_mwh,"fairness":fairness,"physics":physics}
        masks={k:torch.ones((),dtype=torch.bool,device=raw.device) for k in OBJECTIVE_ORDER}
        masks["renewables"]=renew_mask
        normalized={};signed={}
        for k in OBJECTIVE_ORDER:
            scale=self.scales[k]
            if k=="renewables":
                scale=physical.get("renewable_scale_mwh",avail*dt)
                scale=torch.as_tensor(scale,dtype=raw.dtype,device=raw.device).reshape(()).clamp_min(1e-8)
            else: scale=torch.as_tensor(scale,dtype=raw.dtype,device=raw.device).reshape(())
            normalized[k]=torch.where(masks[k],values[k]/scale,torch.zeros_like(values[k]))
            signed[k]=self.objective_weights[k]*OBJECTIVE_SIGN[k]*normalized[k]
        total=torch.stack(list(signed.values())).sum()
        return {"total_loss":total,"raw_components":values,"normalized_components":normalized,
                "signed_weighted_components":signed,"applicability_masks":masks,"numerical_validity":{
                    k:torch.isfinite(v) for k,v in values.items()},"physics_residuals":phys_parts,
                "physics_applicability_masks":phys_masks,"soc_next":soc_next,"p_charge_kw":pch,
                "p_discharge_kw":pdis,"renewable_used_mw":renew_used,"renewable_curtailed_mw":renew_curt,
                "incentive_rate_usd_kwh":incentive_rate,"incentive_signal_target_rate_usd_kwh":signal_target_rate,
                "incentive_payment_usd":incentive_payment,
                "EV_incremental_benefit_usd":ev_benefit,"battery_cycle_cost_usd":cycle_cost_i,
                "battery_calendar_cost_usd":calendar_cost_i,"network_output":flow}
