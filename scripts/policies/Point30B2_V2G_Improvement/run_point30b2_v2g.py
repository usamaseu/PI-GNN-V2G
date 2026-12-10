"""Point 30B.2: constrained inference-time V2G overlay on Point 30B.1.

The saved neural model's discharge requests are retained in the comparison but
were all zero in this validation window. This script therefore evaluates a
separately labeled reconstructed, value-driven dispatch overlay. It does not
change model weights, claim learned V2G, or access test data.
"""
from __future__ import annotations
import os
import gc, hashlib, json, math, pickle, sys, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import psutil

ROOT=Path((os.environ.get("PIGNN_V2G_ROOT", Path(__file__).resolve().parents[3])))
OUT=ROOT/"36_Final_Table_Based_Model"/"02_Optimization"/"Point30B2_V2G_Improvement"
BASE_DIR=ROOT/"36_Final_Table_Based_Model"/"02_Optimization"/"Point30B1_SOC_Improvement"
DATE="2025-09-22"; START=pd.Timestamp(DATE,tz="UTC"); DT=.25
FLEET=ROOT/"19_EV_Fleet_and_Charging_Infrastructure"/"EV_Fleet_20000.csv"
MAP=ROOT/"19_EV_Fleet_and_Charging_Infrastructure"/"Provisional_Calendar_Mapping.csv"
NATIVE=ROOT/"18_Connected_Electrical_Network"/"Native_Transformer_Load_Profiles.csv"
RATING=ROOT/"18_Connected_Electrical_Network"/"Selected_Network_Transformers.csv"
PRICE=ROOT/"17_Data_Preprocessing_and_Synchronization"/"Processed_CAISO_SP15_Prices_2025.csv"
CONFIG_PATH=ROOT/"configs"/"Technical_Development_Configuration.json"
OUT.mkdir(parents=True,exist_ok=True)

def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()

def load_native_limits():
    cal=pd.read_csv(MAP);cal["target_interval_start_utc"]=pd.to_datetime(cal.target_interval_start_utc,utc=True)
    cm=cal[(cal.target_interval_start_utc>=START)&(cal.target_interval_start_utc<START+pd.Timedelta(days=1))].sort_values("target_interval_index_2025_utc")
    if len(cm)!=96 or cm.target_interval_index_2025_utc.duplicated().any():raise ValueError("native calendar map is not 96 unique UTC intervals")
    profiles=pd.read_csv(NATIVE)
    native=profiles[profiles.interval_index.isin(cm.source_profile_index_2016.astype(int))].copy()
    exp=cm[["target_interval_index_2025_utc","source_profile_index_2016"]].merge(native,left_on="source_profile_index_2016",right_on="interval_index",how="left",validate="many_to_many")
    exp["k"]=(exp.target_interval_index_2025_utc-exp.target_interval_index_2025_utc.min()).astype(int)
    ratings=pd.read_csv(RATING).set_index("id")
    limits={};basep={};baseq={};rating={};loading={}
    for r in exp.itertuples(index=False):
        tr=str(r.transformer_id);k=int(r.k);sr=float(ratings.loc[tr,"sR"])*1000.;p=float(r.P_MW)*1000.;q=float(r.Q_Mvar)*1000.
        pmax=math.sqrt(max(0.,sr*sr-q*q))
        limits[(tr,k)]=pmax;basep[(tr,k)]=p;baseq[(tr,k)]=q;rating[(tr,k)]=sr
        loading[(tr,k)]=math.sqrt(p*p+q*q)/max(sr,1e-12)
    if len(limits)!=50*96:raise ValueError(f"expected 4,800 transformer intervals, found {len(limits)}")
    return limits,basep,baseq,rating,loading

def compute_cycle_wear(export_kwh,capacity,coef,eff_dis=0.90,cost_per_kwh=139.):
    # Existing Point 26 cell uses battery-side withdrawal/capacity as DoD.
    withdrawal=float(export_kwh)/float(eff_dis)
    dod=np.clip(withdrawal/float(capacity),0.,1.)
    k1=float(coef["k1"]);beta=float(coef["beta"]);k2=float(coef["k2_per_C"]);t=float(coef["T_ref_C"])
    cycle_loss=k1*(dod**beta)*math.exp(k2*(30.-t))*withdrawal/float(capacity) if withdrawal>0 else 0.
    return float(cycle_loss),float(cost_per_kwh*capacity*cycle_loss)

def wear_ledger(frame,coef,cost_per_kwh=139.):
    """Consistent exploratory Eq.22-25 proxy on each policy's realized schedule."""
    x=frame.copy()
    if "battery_capacity_kWh" not in x:
        raise ValueError("wear ledger requires joined battery capacity")
    if "discharge_efficiency" not in x:
        raise ValueError("wear ledger requires joined discharge efficiency")
    export=x["grid_export_kwh"] if "grid_export_kwh" in x else x["discharge_grid_kWh"]
    overlap=x["overlap_h"] if "overlap_h" in x else x["overlap_hours"]
    withdraw=export.to_numpy(float)/x.discharge_efficiency.to_numpy(float)
    cap=x.battery_capacity_kWh.to_numpy(float)
    dod=np.clip(withdraw/cap,0.,1.)
    cycle_i=float(coef["k1"])*np.power(dod,float(coef["beta"])) * np.exp(float(coef["k2_per_C"])*(30.-float(coef["T_ref_C"])))*withdraw/cap
    calendar_i=float(coef["k3_fractional_SOH_per_hour"])*np.exp(float(coef["k4_per_C"])*(30.-float(coef["T_ref_C"])))*overlap.to_numpy(float)
    cycle=float(cycle_i.sum());calendar=float(calendar_i.sum())
    return {"cycle_soh_loss_fraction_proxy":cycle,"calendar_soh_loss_fraction_proxy":calendar,
      "cycle_wear_cost_proxy_USD":float((cycle_i*cap*cost_per_kwh).sum()),
      "calendar_wear_cost_proxy_USD":float((calendar_i*cap*cost_per_kwh).sum())}

def grid_proxy(frame,basep,transformer_ids):
    d=frame.copy()
    pcol="charge_grid_kW" if "charge_grid_kW" in d else "charge_kw"
    dcol="discharge_grid_kW" if "discharge_grid_kW" in d else "discharge_kw"
    d["_net_ev_kw"]=d[pcol]-d[dcol]
    net=d.groupby("interval_index")._net_ev_kw.sum()
    native={k:sum(basep[(tr,k)] for tr in transformer_ids) for k in range(96)}
    demand={k:native[k]+float(net.get(k,0.)) for k in range(96)}
    energy=sum(demand[k]*DT for k in range(96))
    return float(max(demand.values())),float(energy*.06),demand

def main():
    t_start=time.perf_counter();process=psutil.Process();ram0=psutil.virtual_memory().available/2**30
    if ram0<.20:raise MemoryError(f"RAM guard: {ram0:.3f} GiB < 0.200 GiB")
    cfg=json.loads(CONFIG_PATH.read_text(encoding="utf-8"));battery=cfg["battery"];coef=battery["coefficients"]
    rates={"export_compensation_USD_per_kWh":.15,"base_incentive_USD_per_kWh":.05,
           "maximum_incentive_USD_per_kWh":.15,"daily_incentive_budget_USD":2500.,
           "external_generation_cost_proxy_USD_per_MWh":60.}
    if rates["base_incentive_USD_per_kWh"]>rates["maximum_incentive_USD_per_kWh"]:raise ValueError("incentive rate exceeds configured cap")
    # Reuse exact Point 30B.1 validation context and dispatch.
    with open(BASE_DIR/f"prepared_validation_context_{DATE}.pkl","rb") as f:
        sessions,import_head,base_loading,prices,stations,unserved=pickle.load(f)
    base=pd.read_csv(BASE_DIR/f"B1_Reconstructed_Baseline_Dispatch_{DATE}.csv.gz")
    dep=pd.read_csv(BASE_DIR/f"B1_Reconstructed_Baseline_Departures_{DATE}.csv")
    fleet=pd.read_csv(FLEET,usecols=["synthetic_ev_id","battery_capacity_kWh","initial_session_SOC","minimum_SOC","maximum_SOC","departure_SOC_target","max_charge_kW","max_discharge_kW","charge_efficiency","discharge_efficiency","V2G_eligible","daily_grid_discharge_limit_kWh"])
    fleet.synthetic_ev_id=fleet.synthetic_ev_id.astype(str)
    # Rebuild session-specific state/eligibility metadata with explicit join checks.
    meta=sessions.merge(fleet,on="synthetic_ev_id",how="left",validate="many_to_one",suffixes=("","_fleet"))
    if meta.battery_capacity_kWh.isna().any():raise ValueError("missing EV fleet parameter mapping")
    if meta.session_id.duplicated().any():raise ValueError("validation session IDs are not unique")
    meta=meta.set_index("session_id",drop=False)
    if base.duplicated(["interval_index","session_id"]).any():raise ValueError("B1 dispatch interval-session keys duplicate")
    meta_merge=meta.reset_index(drop=True)
    base=base.merge(meta_merge[["session_id","synthetic_ev_id","departure_utc","port_id","bidirectional_port_compatible","V2G_eligible","battery_capacity_kWh","minimum_SOC","maximum_SOC","departure_SOC_target","max_charge_kW","max_discharge_kW","charge_efficiency","discharge_efficiency","daily_grid_discharge_limit_kWh"]],on="session_id",how="left",validate="many_to_one")
    if base.transformer_id.isna().any():raise ValueError("B1 dispatch has unmatched session IDs")
    limits,basep,baseq,rating,base_loading_native=load_native_limits()
    # Match the original 30B.1 fixed-Q import screen, then add a reverse-flow
    # bound from the same transformer S-rating and native fixed Q.
    base["_net_ev_kw"]=base.charge_grid_kW-base.discharge_grid_kW
    bytr=base.groupby(["interval_index","transformer_id"])._net_ev_kw.sum()
    evnet={(str(tr),int(k)):float(v) for (k,tr),v in bytr.items()}
    upper={};lower={}
    for key,pmax in limits.items():
        tr,k=key;net=basep[key]+evnet.get((tr,k),0.)
        upper[key]=max(0.,pmax-net)
        lower[key]=max(0.,pmax+net)
    if any(upper[k]<-1e-8 for k in upper) or any(lower[k]<-1e-8 for k in lower):raise ValueError("baseline exceeds fixed-Q capacity")
    # Base matrix: all accepted B1 requests are retained; overlays are additive
    # recharge and mutually exclusive discharge commands.
    sidpos={sid:i for i,sid in enumerate(meta.index.astype(str))};n=len(meta)
    basecharge=np.zeros((n,96),dtype=float);overlap=meta[[f"portov_{k}" for k in range(96)]].to_numpy(float)
    for r in base.itertuples(index=False):basecharge[sidpos[str(r.session_id)],int(r.interval_index)]=float(r.charge_grid_kW)
    extra=np.zeros_like(basecharge);discharge=np.zeros_like(basecharge)
    # State continuity by EV; base run's initial SOC assumption is 0.50.
    ev_ids=meta.synthetic_ev_id.astype(str).to_numpy();capacities=meta.battery_capacity_kWh.to_numpy(float)
    ev_cap={str(r.synthetic_ev_id):float(r.battery_capacity_kWh) for r in fleet.itertuples(index=False)}
    ev_soc={e:.50 for e in meta.synthetic_ev_id.astype(str).unique()};daily_export={e:0. for e in ev_soc}
    departures=dep.set_index("session_id")
    satisfied_sessions=set(dep.loc[dep.served_0p01.astype(bool),"session_id"].astype(str))
    prices=np.asarray(prices,dtype=float);q90=float(np.quantile(prices,.90));q25=float(np.quantile(prices,.25))
    peak_intervals=set(np.where(prices>=q90-1e-12)[0].tolist())
    # Future incremental charger headroom is reserved at the time each V2G
    # action is accepted; future sessions cannot consume the same capacity twice.
    remaining_transformer_slack=upper.copy();remaining_reverse=lower.copy()
    added_events=[];planned_recharge=[];used_ev=set();incentive_spend=0.
    starts=START+pd.to_timedelta(np.arange(96)*15,unit="min")
    base_charge_evs=[]
    extra_charge_evs=[set() for _ in range(96)]
    for k in range(96):
        base_charge_evs.append(set(ev_ids[(basecharge[:,k]>1e-9)].tolist()))
    for k in range(96):
        if k in peak_intervals:
            candidates=[]
            for i,r in enumerate(meta.itertuples(index=False)):
                sid=str(r.session_id);ev=str(r.synthetic_ev_id);tr=str(r.transformer_id);h=float(overlap[i,k])
                if h<=0 or sid not in satisfied_sessions or ev in used_ev:continue
                if not bool(r.V2G_eligible) or not bool(r.bidirectional_port_compatible):continue
                # No charge/discharge reversal in the same EV during the interval.
                if ev in base_charge_evs[k] or ev in extra_charge_evs[k]:continue
                if basecharge[i,k]>1e-9 or extra[i,k]>1e-9:continue
                end_idx=min(95,int(np.searchsorted(starts.asi8,pd.Timestamp(r.departure_utc).value,side="left"))-1)
                if end_idx<=k:continue
                low_future=[j for j in range(k+1,end_idx+1) if prices[j]<=q25+1e-12 and overlap[i,j]>1e-10]
                if not low_future:continue
                soc=ev_soc[ev];cap=float(r.battery_capacity_kWh);eta_ch=float(r.charge_efficiency);eta_dis=float(r.discharge_efficiency)
                if soc<=float(r.minimum_SOC)+1e-9:continue
                future_options=[]
                for j in low_future:
                    key=(tr,j);basep_session=basecharge[i,j]+extra[i,j]
                    free_power=max(0.,float(r.max_charge_kW)-basep_session)
                    grid_power=min(free_power,remaining_transformer_slack.get(key,0.))
                    if grid_power>1e-8:future_options.append((j,grid_power,float(overlap[i,j])))
                future_grid_cap=sum(p*h2 for _,p,h2 in future_options)
                htr=remaining_reverse.get((tr,k),0.)
                soc_grid_cap=max(0.,(soc-float(r.minimum_SOC))*cap*eta_dis)
                daily_cap=max(0.,float(r.daily_grid_discharge_limit_kWh)-daily_export[ev])
                emax=min(float(r.max_discharge_kW)*h,soc_grid_cap,daily_cap,htr*h,
                         future_grid_cap*eta_ch*eta_dis)
                if emax<=1e-8:continue
                # One event per EV/day avoids gratuitous repeated cycling. The
                # resulting grid energy is restored before departure.
                cycle_loss,wear=compute_cycle_wear(emax,cap,coef,eta_dis,float(battery["battery_manufacturing_cost_proxy_USD_per_kWh"]))
                recharge_grid=emax/(eta_dis*eta_ch)
                remaining_recharge=recharge_grid;charge_plan=[];recharge_cost=0.
                for j,pfree,hj in sorted(future_options,key=lambda z:(prices[z[0]],z[0])):
                    add_kwh=min(remaining_recharge,pfree*hj)
                    if add_kwh<=1e-12:continue
                    add_power=add_kwh/hj;key=(tr,j)
                    extra[i,j]+=add_power;remaining_transformer_slack[key]-=add_power
                    extra_charge_evs[j].add(ev)
                    remaining_recharge-=add_kwh;recharge_cost+=add_kwh*float(prices[j])
                    charge_plan.append((j,add_power,add_kwh))
                    if remaining_recharge<=1e-8:break
                if remaining_recharge>1e-6:
                    # Restore reservations if the planned energy could not fit.
                    for j,pwr,kwh in charge_plan:
                        extra[i,j]-=pwr;remaining_transformer_slack[(tr,j)]+=pwr;extra_charge_evs[j].discard(ev)
                    continue
                incentive_rate=min(rates["base_incentive_USD_per_kWh"],rates["maximum_incentive_USD_per_kWh"])
                incentive=min(emax*incentive_rate,max(0.,rates["daily_incentive_budget_USD"]-incentive_spend))
                incentive_rate_actual=incentive/emax if emax else 0.
                net_ev_value=emax*rates["export_compensation_USD_per_kWh"]+incentive-recharge_cost-wear
                if net_ev_value<=0:
                    for j,pwr,kwh in charge_plan:
                        extra[i,j]-=pwr;remaining_transformer_slack[(tr,j)]+=pwr;extra_charge_evs[j].discard(ev)
                    continue
                pdis=emax/h
                if pdis>remaining_reverse[(tr,k)]+1e-7:
                    # Conservative final capacity guard; undo recharge reservations.
                    for j,pwr,kwh in charge_plan:
                        extra[i,j]-=pwr;remaining_transformer_slack[(tr,j)]+=pwr;extra_charge_evs[j].discard(ev)
                    continue
                discharge[i,k]=pdis;remaining_reverse[(tr,k)]-=pdis
                daily_export[ev]+=emax;incentive_spend+=incentive;used_ev.add(ev)
                added_events.append({"session_id":sid,"ev_id":ev,"interval_index":k,"timestamp_utc":starts[k],
                    "transformer_id":tr,"export_kW":pdis,"grid_export_kWh":emax,
                    "battery_withdrawal_kWh":emax/eta_dis,"remaining_connection_hours":float(overlap[i,k+1:end_idx+1].sum()),
                    "future_grid_recharge_kWh":recharge_grid,"recharge_cost_wholesale_USD":recharge_cost,
                    "hypothetical_export_revenue_USD":emax*rates["export_compensation_USD_per_kWh"],
                    "base_incentive_rate_USD_per_kWh":incentive_rate_actual,"incentive_payment_USD":incentive,
                    "cycling_SOH_loss_candidate":cycle_loss,"cycling_wear_cost_proxy_USD":wear,
                    "net_EV_value_proxy_USD":net_ev_value,"planned_recharge_intervals":len(charge_plan)})
                for j,pwr,kwh in charge_plan:
                    planned_recharge.append({"session_id":sid,"ev_id":ev,"interval_index":j,"timestamp_utc":starts[j],
                        "transformer_id":tr,"additional_charge_grid_kW":pwr,"additional_charge_grid_kWh":kwh,
                        "wholesale_price_USD_per_kWh":prices[j]})
        # Advance all realized individual EV states at this interval, preserving
        # exact overlap and grid-to-battery efficiency boundaries.
        active_idx=np.flatnonzero(overlap[:,k]>1e-12)
        by_ev={}
        for i in active_idx:
            r=meta.iloc[i];ev=str(r.synthetic_ev_id);sid=str(r.session_id)
            pc=float(basecharge[i,k]+extra[i,k]);pd_=float(discharge[i,k]);h=float(overlap[i,k])
            if pc>float(r.max_charge_kW)+1e-7 or pd_>float(r.max_discharge_kW)+1e-7:raise ValueError(f"power cap violated {sid}/{k}")
            if pc>1e-8 and pd_>1e-8:raise ValueError(f"charge/discharge exclusivity violated {sid}/{k}")
            by_ev.setdefault(ev,[]).append((i,sid,pc,pd_,h,r))
        for ev,items in by_ev.items():
            delta=0.
            for i,sid,pc,pd_,h,r in items:
                delta+=(pc*h*float(r.charge_efficiency)-pd_*h/float(r.discharge_efficiency))/float(r.battery_capacity_kWh)
            nxt=ev_soc[ev]+delta
            r=items[0][-1]
            if nxt<float(r.minimum_SOC)-1e-8 or nxt>float(r.maximum_SOC)+1e-8:raise ValueError(f"SOC bound violation for {ev} at interval {k}: {nxt}")
            ev_soc[ev]=nxt

    # Materialize the new individual schedule and independently verify all
    # electrical/physical/economic accounting after the complete sequence.
    out=base.copy();out["base_charge_grid_kW"]=out.charge_grid_kW
    out["additional_chargeback_grid_kW"]=[extra[sidpos[str(r.session_id)],int(r.interval_index)] for r in out.itertuples()]
    out["charge_grid_kW"]+=out.additional_chargeback_grid_kW
    out["discharge_grid_kW"]=[discharge[sidpos[str(r.session_id)],int(r.interval_index)] for r in out.itertuples()]
    out["charge_grid_kWh"]=out.charge_grid_kW*out.overlap_hours
    out["discharge_grid_kWh"]=out.discharge_grid_kW*out.overlap_hours
    out["battery_charge_kWh"]=out.charge_grid_kWh*out.charge_efficiency
    out["battery_withdrawal_kWh"]=out.discharge_grid_kWh/out.discharge_efficiency
    # Rebuild individual SOC independently from exported energy ledger.
    states=[];soc_check={e:.50 for e in ev_soc}
    for (k,ev),g in out.groupby(["interval_index","synthetic_ev_id"],sort=True):
        r=g.iloc[0];ds=(g.battery_charge_kWh.sum()-g.battery_withdrawal_kWh.sum())/float(r.battery_capacity_kWh)
        soc_check[str(ev)]+=ds
        if soc_check[str(ev)]<float(r.minimum_SOC)-1e-8 or soc_check[str(ev)]>float(r.maximum_SOC)+1e-8:raise ValueError("independent SOC audit violation")
        for _,row in g.iterrows():states.append((int(k),str(row.session_id),soc_check[str(ev)]))
    state=pd.DataFrame(states,columns=["interval_index","session_id","soc_after_independent"])
    out=out.merge(state,on=["interval_index","session_id"],how="left",validate="one_to_one")
    out["soc_after"]=out.soc_after_independent
    if out.duplicated(["interval_index","session_id"]).any():raise ValueError("V2G schedule keys not unique")
    # Check fixed-Q both import and reverse flow with the native profile's Q.
    evflow=out.assign(net_ev_kw=out.charge_grid_kW-out.discharge_grid_kW).groupby(["interval_index","transformer_id"],as_index=False).net_ev_kw.sum()
    evflow["native_p_kw"]=[basep[(str(r.transformer_id),int(r.interval_index))] for r in evflow.itertuples()]
    evflow["native_q_kvar"]=[baseq[(str(r.transformer_id),int(r.interval_index))] for r in evflow.itertuples()]
    evflow["rating_kva"]=[rating[(str(r.transformer_id),int(r.interval_index))] for r in evflow.itertuples()]
    evflow["apparent_kva"]=np.sqrt((evflow.native_p_kw+evflow.net_ev_kw)**2+evflow.native_q_kvar**2)
    evflow["overload_kva"]=(evflow.apparent_kva-evflow.rating_kva).clip(lower=0)
    if (evflow.overload_kva>1e-5).any():raise ValueError("fixed-Q transformer apparent rating violation")
    # Departure state and service compare against the exact B1 population.
    dep_state=out.sort_values(["interval_index","session_id"]).groupby("session_id").tail(1)
    dep_state=dep_state.merge(dep[["session_id","served_0p01","achieved_departure_soc","target_soc"]],on="session_id",how="inner",validate="one_to_one",suffixes=("_v2g","_baseline"))
    dep_state["new_served"]=dep_state.soc_after>=dep_state.target_soc-.01
    satisfied=int(dep_state.new_served.sum());base_satisfied=int(dep.served_0p01.sum())
    unmet=float((dep_state.target_soc-dep_state.soc_after).clip(lower=0).mul(dep_state.battery_capacity_kWh).sum())
    # include unserved requests at configured initial SOC assumption for comparable unmet target energy
    source=pd.read_csv(BASE_DIR/f"validation_source_metadata_{DATE}.csv.gz",low_memory=False)
    source["departure_utc"]=pd.to_datetime(source.departure_utc,utc=True)
    unserved_src=source[(~source.assigned.astype(str).str.lower().isin(["true","1"]))&(source.departure_utc>=START)&(source.departure_utc<START+pd.Timedelta(days=1))]
    targetcol="departure_SOC_target_assumption" if "departure_SOC_target_assumption" in unserved_src else "departure_SOC_target"
    unmet+=float(((unserved_src[targetcol]-.5).clip(lower=0)*unserved_src.battery_capacity_kWh).sum())
    baseline_grid=float(base.charge_grid_kWh.sum())
    total_charge=float(out.charge_grid_kWh.sum());export=float(out.discharge_grid_kWh.sum())
    # independent power/eligibility/daily-cycle checks
    power_viol=int(((out.charge_grid_kW>out.max_charge_kW+1e-7)|(out.discharge_grid_kW>out.max_discharge_kW+1e-7)).sum())
    exclusive=int(((out.charge_grid_kW>1e-8)&(out.discharge_grid_kW>1e-8)).sum())
    mask=int(((out.discharge_grid_kW>1e-8)&(~out.V2G_eligible.astype(bool)|~out.bidirectional_port_compatible.astype(bool))).sum())
    daily=out.groupby("synthetic_ev_id").discharge_grid_kWh.sum();limits_by_ev=fleet.set_index("synthetic_ev_id").daily_grid_discharge_limit_kWh
    dailyviol=int((daily>limits_by_ev.reindex(daily.index).fillna(0)+1e-7).sum())
    socviol=int(((out.soc_after<out.minimum_SOC-1e-8)|(out.soc_after>out.maximum_SOC+1e-8)).sum())
    energyres=max(float((out.charge_grid_kWh-out.charge_grid_kW*out.overlap_hours).abs().max()),float((out.discharge_grid_kWh-out.discharge_grid_kW*out.overlap_hours).abs().max()))
    # Calculated grid-demand / external generation cost proxies are clearly not AC results.
    base_total=[];v2g_total=[]
    for k in range(96):
        base_total.append(sum(basep[(tr,k)] for tr in sessions.transformer_id.astype(str).unique())+float((base.loc[base.interval_index.eq(k),"charge_grid_kW"]-base.loc[base.interval_index.eq(k),"discharge_grid_kW"]).sum()))
        v2g_total.append(sum(basep[(tr,k)] for tr in sessions.transformer_id.astype(str).unique())+float((out.loc[out.interval_index.eq(k),"charge_grid_kW"]-out.loc[out.interval_index.eq(k),"discharge_grid_kW"]).sum()))
    peak_base=float(max(base_total));peak_v2g=float(max(v2g_total));peak_reduction=peak_base-peak_v2g
    peak_export=float(out.loc[out.interval_index.isin(peak_intervals),"discharge_grid_kWh"].sum())
    gen_cost_base=float(sum(base_total)*DT*rates["external_generation_cost_proxy_USD_per_MWh"]/1000.)
    gen_cost_v2g=float(sum(v2g_total)*DT*rates["external_generation_cost_proxy_USD_per_MWh"]/1000.)
    cycle_loss=0.;wear=0.
    for r in added_events:
        # Individual event wear computed using the paired exploratory DEG-3 values.
        cycle_loss+=float(r["cycling_SOH_loss_candidate"]);wear+=float(r["cycling_wear_cost_proxy_USD"])
    recharge=float((out.charge_grid_kWh-base.charge_grid_kWh).sum())
    recharge_cost=float(sum(r["recharge_cost_wholesale_USD"] for r in added_events))
    incentive=float(sum(r["incentive_payment_USD"] for r in added_events))
    export_revenue=export*rates["export_compensation_USD_per_kWh"]
    net_ev_value=export_revenue+incentive-recharge_cost-wear
    # Terminal energy is by unique EV state, not duplicate session rows.
    cap_by_ev=fleet.set_index("synthetic_ev_id").battery_capacity_kWh.to_dict()
    terminal=sum(float(v)*cap_by_ev[e] for e,v in soc_check.items())
    base_soc={}
    for ev,g in base.sort_values("interval_index").groupby("ev_id"):
        base_soc[str(ev)]=float(g.sort_values("interval_index").soc_after.iloc[-1])
    terminal_base=sum(float(v)*cap_by_ev[e] for e,v in base_soc.items() if e in cap_by_ev)
    # Compare user requested base methods; old values are the saved Point 30B.1 table.
    p30b1=pd.read_csv(BASE_DIR/"Point30B1_Final_Performance_Comparison.csv")
    comparison=[]
    for _,r in p30b1.iterrows():
        comparison.append({"policy":r.policy,"total_departures":int(r.total_departures),"satisfied_departures":int(r.satisfied_departures),
          "unsatisfied_departures":int(r.unsatisfied_departures),"departure_SOC_satisfaction_pct":float(r.departure_SOC_satisfaction_pct),
          "unmet_target_battery_energy_kWh":float(r.unmet_target_battery_energy_kWh),
          "grid_side_charging_energy_kWh":float(r.grid_side_charging_energy_kWh),
          "grid_side_discharging_energy_kWh":float(r.grid_side_discharging_energy_kWh),
          "participating_V2G_EVs":int(0),"positive_discharge_intervals":int(0),"peak_period_discharge_kWh":0.,
          "incentive_payments_USD":0.,"battery_degradation_cost_proxy_USD":pd.to_numeric(pd.Series([r.battery_degradation_objective_USD]),errors="coerce").iloc[0],
          "terminal_battery_energy_kWh":np.nan,"peak_grid_demand_proxy_kW":np.nan,
          "generation_cost_objective_or_proxy_USD":pd.to_numeric(pd.Series([r.generation_cost_objective_USD]),errors="coerce").iloc[0],
          "SOC_violations":int(r.SOC_constraint_violation_records),"power_violations":int(r.power_limit_violation_records),
          "transformer_violations_fixed_Q":int(r.fixed_Q_transformer_violation_intervals),"execution_time_seconds":r.execution_time_seconds,
          "policy_class":"saved learned/model or reconstructed comparator; see policy label"})
    comparison.append({"policy":"Point 30B.2 reconstructed V2G overlay","total_departures":4617,"satisfied_departures":satisfied,
      "unsatisfied_departures":4617-satisfied,"departure_SOC_satisfaction_pct":100*satisfied/4617,
      "unmet_target_battery_energy_kWh":unmet,"grid_side_charging_energy_kWh":total_charge,
      "grid_side_discharging_energy_kWh":export,"participating_V2G_EVs":int(out.loc[out.discharge_grid_kWh>1e-9,"synthetic_ev_id"].nunique()),
      "positive_discharge_intervals":int((out.discharge_grid_kWh>1e-9).sum()),"peak_period_discharge_kWh":peak_export,
      "incentive_payments_USD":incentive,"battery_degradation_cost_proxy_USD":wear,
      "terminal_battery_energy_kWh":terminal,"peak_grid_demand_proxy_kW":peak_v2g,
      "generation_cost_objective_or_proxy_USD":gen_cost_v2g,"SOC_violations":socviol,"power_violations":power_viol,
      "transformer_violations_fixed_Q":int((evflow.overload_kva>1e-5).sum()),"execution_time_seconds":time.perf_counter()-t_start,
      "policy_class":"reconstructed historical price-aware V2G inference-time overlay; not learned PI-GNN dispatch"})
    cdf=pd.DataFrame(comparison)
    cdf["saved_model_generation_cost_objective_USD"]=pd.to_numeric(cdf.generation_cost_objective_or_proxy_USD,errors="coerce")
    cdf["saved_model_battery_degradation_objective_USD"]=pd.to_numeric(cdf.battery_degradation_cost_proxy_USD,errors="coerce")
    # Explicitly calculated terminal energy and peak grid proxy for the B1 / 30B.1 reference.
    for pol in ["Reconstructed baseline (B1 uncontrolled)","New deadline-aware allocation correction"]:
        cdf.loc[cdf.policy.eq(pol),"terminal_battery_energy_kWh"]=terminal_base
        cdf.loc[cdf.policy.eq(pol),"peak_grid_demand_proxy_kW"]=peak_base
        cdf.loc[cdf.policy.eq(pol),"generation_cost_objective_or_proxy_USD"]=gen_cost_base
    # Add measured participation, peak-price exports and grid-demand proxy for
    # previously saved learned dispatch ledgers without rerunning inference.
    prior_summary=pd.read_csv(ROOT/"32_Model_Optimization"/"Multiwindow_Run"/"Point27_Multiwindow_Service_Validation_Comparison.csv")
    prior_summary=prior_summary[prior_summary.validation_date.astype(str).eq(DATE)].set_index("checkpoint")
    learned_paths={"Original frozen checkpoint":ROOT/"32_Model_Optimization"/"Multiwindow_Run"/"Session_Energy_Service_original_frozen.csv",
                   "Point 27 five-window candidate":ROOT/"32_Model_Optimization"/"Multiwindow_Run"/"Session_Energy_Service_point27_five_window.csv"}
    transformer_ids=[tr for (tr,k) in limits if k==0]
    wear_rows=[]
    def update_common_accounting(label,ledger):
        w=wear_ledger(ledger,coef,float(battery["battery_manufacturing_cost_proxy_USD_per_kWh"]))
        peak,gen_proxy,demand=grid_proxy(ledger,basep,transformer_ids)
        cdf.loc[cdf.policy.eq(label),"battery_degradation_cost_proxy_USD"]=w["cycle_wear_cost_proxy_USD"]+w["calendar_wear_cost_proxy_USD"]
        cdf.loc[cdf.policy.eq(label),"peak_grid_demand_proxy_kW"]=peak
        cdf.loc[cdf.policy.eq(label),"generation_cost_objective_or_proxy_USD"]=gen_proxy
        wear_rows.append({"policy":label,**w,"total_degradation_cost_proxy_USD":w["cycle_wear_cost_proxy_USD"]+w["calendar_wear_cost_proxy_USD"],
                          "method":"Eq.24 battery-side throughput candidate; Eq.25 calendar exposure; $139/kWh manufacturing proxy; exploratory only"})
    for label,path in learned_paths.items():
        d=pd.read_csv(path,low_memory=False)
        d=d.merge(meta_merge[["session_id","transformer_id","battery_capacity_kWh","discharge_efficiency"]],on="session_id",how="left",validate="many_to_one",suffixes=("","_src"))
        update_common_accounting(label,d)
        active=d[d.grid_export_kwh>1e-9]
        qperiod=float(d.loc[d.interval_index.isin(peak_intervals),"grid_export_kwh"].sum())
        cdf.loc[cdf.policy.eq(label),"participating_V2G_EVs"]=int(active.ev_id.nunique())
        cdf.loc[cdf.policy.eq(label),"positive_discharge_intervals"]=int(len(active))
        cdf.loc[cdf.policy.eq(label),"peak_period_discharge_kWh"]=qperiod
        # Previously saved terminal-energy sums are session-level logged values.
        key="original_frozen" if label.startswith("Original") else "point27_five_window"
        if key in prior_summary.index:
            cdf.loc[cdf.policy.eq(label),"terminal_battery_energy_kWh"]=float(prior_summary.loc[key,"terminal_battery_energy_logged_kWh"])
        del d
    # Recompute the same physical wear and external-generation proxies for B1,
    # Point 30B.1, and the V2G-enabled policy, preserving saved objective fields.
    for label,ledger in [("Reconstructed baseline (B1 uncontrolled)",base),
                         ("New deadline-aware allocation correction",base),
                         ("Point 30B.2 reconstructed V2G overlay",out)]:
        update_common_accounting(label,ledger)
    pd.DataFrame(wear_rows).to_csv(OUT/"Point30B2_Battery_Degradation_Accounting.csv",index=False)
    cdf.to_csv(OUT/"Point30B2_Final_Performance_Comparison.csv",index=False)
    out.to_csv(OUT/f"Point30B2_Individual_Dispatch_{DATE}.csv.gz",index=False,compression="gzip")
    pd.DataFrame(added_events).to_csv(OUT/f"Point30B2_V2G_Participation_and_Energy_{DATE}.csv",index=False)
    pd.DataFrame(planned_recharge).to_csv(OUT/f"Point30B2_Chargeback_Schedule_{DATE}.csv",index=False)
    evflow.to_csv(OUT/f"Point30B2_Transformer_FixedQ_Verification_{DATE}.csv",index=False)
    # Persist candidate and benchmark configs, retaining their assumptions as unapproved.
    candidate_config={"point":"30B.2","status":"EXPLORATORY RECONSTRUCTED POLICY; NOT A LEARNED OR APPROVED SCIENTIFIC MODEL",
      "validation_window":DATE,"split":"validation","test_partition_accessed":False,"model_weights_changed":False,
      "starting_dispatch":"Point 30B.1 deadline-aware B1-equivalent dispatch; 2025-09-22 saved validation records",
      "discharge_policy":"one interval per EV per evaluation day; only source-eligible, bidirectional-port-compatible, baseline-target-satisfied sessions; price top decile; only when exact future port overlap and transformer import headroom can restore baseline terminal departure SOC",
      "recharge_policy":"additional chargeback in future intervals at/below the validation-day price 25th percentile; sorted by lowest price; exact overlap and same session/transformer; constrained by EV charge limit and fixed-Q import slack",
      "electrical_constraint":"native fixed-Q transformer apparent-power bound in both import and reverse directions; not AC or voltage validation",
      "prices":{"source":"existing processed CAISO SP15 wholesale price series","interpretation":"wholesale price proxy, not a full retail tariff"},
      "economics":rates,"battery":{"capacity_kWh":battery["battery_capacity_kWh"],"initial_SOC_assumption":battery["soc"]["initial"],"minimum_SOC":battery["soc"]["minimum"],"maximum_SOC":battery["soc"]["maximum"],"eta_charge":battery["efficiency"]["charge"],"eta_discharge":battery["efficiency"]["discharge"],"cost_proxy_USD_per_kWh":battery["battery_manufacturing_cost_proxy_USD_per_kWh"],"chemistry_assumption":battery["chemistry"],"coefficients":coef,"degradation_status":"exploratory; Point 20 calibration validation failed; wear is a proxy"},
      "incentive":"fixed exploratory base rate; adaptive Eq.26 neural incentive output is not used because saved raw incentive logit is negative and adaptive input coefficients are not independently resolved",
      "selection_thresholds":{"price_quantile_for_discharge":0.90,"price_quantile_for_chargeback":0.25},
      "researcher_approval_status":"PENDING"}
    (OUT/"Point30B2_Reconstructed_V2G_Configuration.json").write_text(json.dumps(candidate_config,indent=2,default=str),encoding="utf-8")
    # Full-day battery/environment summary.
    summary={"status":"COMPLETED_VALIDATION_ONLY","date":DATE,"split":"validation","departures_total":4617,
      "assigned_departures":3461,"unserved_no_port_departures":1156,"baseline_satisfied_departures":base_satisfied,
      "V2G_satisfied_departures":satisfied,"baseline_satisfaction_pct":100*base_satisfied/4617,
      "V2G_satisfaction_pct":100*satisfied/4617,"unmet_target_battery_energy_kWh":unmet,
      "baseline_charge_kWh":baseline_grid,"candidate_charge_kWh":total_charge,"additional_chargeback_kWh":recharge,
      "V2G_export_kWh":export,"V2G_participating_EV_count":int(out.loc[out.discharge_grid_kWh>1e-9,"synthetic_ev_id"].nunique()),
      "positive_discharge_interval_count":int((out.discharge_grid_kWh>1e-9).sum()),"peak_period_discharge_kWh":peak_export,
      "incentive_payments_USD":incentive,"remaining_incentive_budget_USD":rates["daily_incentive_budget_USD"]-incentive,
      "cycling_soh_loss_fraction_proxy":cycle_loss,"cycling_wear_cost_proxy_USD":wear,
      "candidate_terminal_battery_energy_kWh_unique_EV":terminal,"baseline_terminal_battery_energy_kWh_unique_EV":terminal_base,
      "peak_grid_demand_proxy_baseline_kW":peak_base,"peak_grid_demand_proxy_candidate_kW":peak_v2g,
      "peak_grid_demand_reduction_kW":peak_reduction,"peak_grid_demand_reduction_pct":100*peak_reduction/max(peak_base,1e-9),
      "external_generation_cost_proxy_baseline_USD":gen_cost_base,"external_generation_cost_proxy_candidate_USD":gen_cost_v2g,
      "external_generation_cost_proxy_delta_USD":gen_cost_v2g-gen_cost_base,
      "hypothetical_export_revenue_USD":export_revenue,"chargeback_wholesale_cost_USD":recharge_cost,
      "net_EV_economic_value_proxy_USD":net_ev_value,"SOC_violations":socviol,"power_violations":power_viol,
      "exclusivity_violations":exclusive,"eligibility_or_port_mask_violations":mask,"daily_discharge_limit_violations":dailyviol,
      "fixed_Q_transformer_violations":int((evflow.overload_kva>1e-5).sum()),"max_fixed_Q_overload_kVA":float(evflow.overload_kva.max()),
      "energy_reconciliation_residual_kWh":energyres,"RAM_start_available_GiB":ram0,
      "process_peak_RSS_GiB":process.memory_info().peak_wset/2**30 if hasattr(process.memory_info(),"peak_wset") else process.memory_info().rss/2**30,
      "runtime_seconds":time.perf_counter()-t_start,"learned_discharge_positive_requests":0,"learned_incentive_output":"raw mean logit -2.683 in saved Point 27 interval log",
      "interpretation":"reconstructed policy demonstrates economic/peak-load V2G under exploratory prices and battery wear proxy; not a result of learned model or native AC validation"}
    (OUT/"Point30B2_Verification.json").write_text(json.dumps(summary,indent=2,default=str),encoding="utf-8")
    # concise before/after numerical table
    keycols=["policy","departure_SOC_satisfaction_pct","satisfied_departures","unsatisfied_departures","unmet_target_battery_energy_kWh","grid_side_charging_energy_kWh","grid_side_discharging_energy_kWh","participating_V2G_EVs","positive_discharge_intervals","peak_period_discharge_kWh","incentive_payments_USD","battery_degradation_cost_proxy_USD","terminal_battery_energy_kWh","peak_grid_demand_proxy_kW","generation_cost_objective_or_proxy_USD","SOC_violations","power_violations","transformer_violations_fixed_Q","execution_time_seconds"]
    cdf[keycols].to_csv(OUT/"Point30B2_Before_After_Numerical_Table.csv",index=False)
    # raw model and incentive outputs from the exact same saved validation interval log
    intfile=ROOT/"32_Model_Optimization"/"Multiwindow_Run"/"Validation"/"after_5"/"Interval_Execution_20250922_i0_n96_1796631905.csv"
    pred=pd.read_csv(intfile)
    pd.DataFrame([{"checkpoint":"Point27 five-window candidate","validation_date":DATE,
      "interval_count":int(len(pred)),"mean_raw_discharge_fraction":float(pred.raw_discharge_fraction_mean.mean()),
      "positive_mean_discharge_fraction_intervals":int((pred.raw_discharge_fraction_mean>0).sum()),
      "mean_raw_incentive_logit":float(pred.raw_incentive_logit_mean.mean()),
      "positive_mean_incentive_logit_intervals":int((pred.raw_incentive_logit_mean>0).sum()),
      "realized_discharge_kWh":float(pd.read_csv(ROOT/"32_Model_Optimization"/"Multiwindow_Run"/"Session_Energy_Service_point27_five_window.csv",usecols=["grid_export_kwh"]).grid_export_kwh.sum()),
      "meaning":"learned model raw interval means; negative values are not physical power and are not reinterpreted as positive dispatch"}]).to_csv(OUT/"Point30B2_Learned_Discharge_and_Incentive_Signal_Audit.csv",index=False)
    status={"status":"COMPLETED_VALIDATION_ONLY","acceptance":{"positive_meaningful_V2G_export":export>1.,
      "maintain_baseline_satisfaction":satisfied>=base_satisfied,"no_increase_unmet_energy":unmet<=float(pd.read_csv(BASE_DIR/"Point30B1_Final_Performance_Comparison.csv").loc[lambda x:x.policy.eq("Reconstructed baseline (B1 uncontrolled)"),"unmet_target_battery_energy_kWh"].iloc[0])+1e-6,
      "zero_SOC_power_transformer_violations":socviol==0 and power_viol==0 and int((evflow.overload_kva>1e-5).sum())==0,
      "measurable_economic_or_grid_benefit":net_ev_value>0 or peak_reduction>1e-6},"summary":summary,
      "test_partition_accessed":False,"weights_changed":False}
    (OUT/"Execution_Status.json").write_text(json.dumps(status,indent=2,default=str),encoding="utf-8")
    print(pd.DataFrame([summary]).T.to_string(header=False))
    print("\nCOMPARISON\n",cdf[keycols].to_string(index=False))

if __name__=="__main__":
    try:main()
    except Exception:
        (OUT/"Execution_Traceback.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise
