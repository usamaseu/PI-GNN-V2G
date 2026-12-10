"""Recurrent, actual-training-window PI-GNN-V2G development trainer.

This is an exploratory training driver, not a production experiment. The
generalized window adapter can supply date-specific contexts while preserving
this recurrent objective and projection boundary. Predicted differentiable
SOC remains separate from realized SciPy-projected states.
"""
from __future__ import annotations
import os
import argparse, gc, json, math, os, sys, time, hashlib
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import psutil
import torch
from torch.utils.checkpoint import checkpoint
import pandapower as pp
from pandapower.converter.pypower import to_ppc

ROOT=Path((os.environ.get("PIGNN_V2G_ROOT", Path(__file__).resolve().parents[2])))
OUT=ROOT/"27_Temporal_Training"
BASE=ROOT/"26A_Critical_Blocker_Resolution"
OBJOUT=BASE/"Actual_Execution_Results"/"Objective_Integration"
GRAPH=ROOT/"20_Dynamic_Heterogeneous_Graph"
FLEETDIR=ROOT/"19_EV_Fleet_and_Charging_Infrastructure"
STATE_DIR=ROOT/"25B_Dynamic_EV_State_Engine"
MODEL_DIR=ROOT/"25A_Equation_Verification_and_Model_Integration"
MILP_DIR=ROOT/"26_Master_Research_Completion"/"22F_Algorithm_Integration"
ENV_PY=Path(sys.executable)
DAY="2025-01-01"; DT=.25
sys.path.insert(0,str(MODEL_DIR));sys.path.insert(0,str(BASE));sys.path.insert(0,str(MILP_DIR));sys.path.insert(0,str(STATE_DIR))
from pignn_v2g.dataset_loader import load_window,load_dynamic_session_edges
from pignn_v2g.actual_graph import typed_inputs
from mask_aware_typed_model import MaskAwareTypedGraphCandidate
from integrated_pignn_objective import IntegratedPIGNNObjective
from differentiable_native_powerflow import SparseNativePowerFlow
from sparse_bidirectional_projection import ProjectionInput,solve_sparse_projection
from pignn_state.state_engine import EVStateEngine

def jread(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def write_json(p,x): Path(p).write_text(json.dumps(x,indent=2,default=str),encoding="utf-8")
def need_ram(min_gib=.25):
    a=psutil.virtual_memory().available/1024**3
    if a<min_gib: raise MemoryError(f"RAM guard: available {a:.3f} GiB < {min_gib:.3f} GiB")
    return a

def initialize_engine(fleet,evtraj,start):
    records=fleet.to_dict("records"); eng=EVStateEngine(records)
    prior=evtraj[evtraj.interval_index<start]
    if not prior.empty:
        last=prior.sort_values("interval_index").groupby("synthetic_ev_id",as_index=False).tail(1)
        for r in last.itertuples():
            s=eng.states.get(str(r.synthetic_ev_id))
            if s is not None:
                s.soc=float(r.SOC_after);s.daily_discharge_grid_kwh=float(r.daily_discharge_grid_kWh)
                s.daily_reset_utc_date=DAY
    return eng

def load_bidi_for_sessions(session_ids):
    found={}; wanted=set(map(str,session_ids)); src=FLEETDIR/"Synthetic_EV_Sessions_2025.csv"
    for c in pd.read_csv(src,usecols=["session_id","bidirectional_port_compatible"],chunksize=120000,low_memory=False):
        q=c[c.session_id.astype(str).isin(wanted)]
        found.update({str(r.session_id):bool(r.bidirectional_port_compatible) for r in q.itertuples()})
        if len(found)>=len(wanted): break
    return found

def prepare(start,length,device,run_id):
    """Lazily load one training day and static native network data."""
    win=load_window(GRAPH,DAY,training_only=True)
    dyn=load_dynamic_session_edges(GRAPH,DAY,split="train")
    inv=pd.read_csv(GRAPH/"Heterogeneous_Graph_Node_Inventory.csv")
    clusters=inv[inv.node_type.eq("ev_cluster")].sort_values("node_index").reset_index(drop=True)
    transformers=inv[inv.node_type.eq("transformer")].sort_values("node_index").reset_index(drop=True)
    cids=clusters.node_id.astype(str).tolist(); tids=transformers.node_id.astype(str).tolist()
    evtraj=pd.read_csv(STATE_DIR/"Training_Window_EV_State_Trajectories.csv",low_memory=False)
    cst=pd.read_csv(STATE_DIR/"Training_Window_Cluster_State_Trajectories.csv",low_memory=False)
    fleet=pd.read_csv(FLEETDIR/"EV_Fleet_20000.csv",low_memory=False)
    clmap=pd.read_csv(FLEETDIR/"EV_Cluster_Inventory_200.csv").set_index("EV_cluster_id")
    stationmap=pd.read_csv(FLEETDIR/"Station_Bus_Transformer_Mapping.csv").set_index("station_id")
    capmap=pd.read_csv(ROOT/"18_Connected_Electrical_Network"/"Selected_Network_Transformers.csv").set_index("id")
    profiles=pd.read_csv(ROOT/"18_Connected_Electrical_Network"/"Native_Transformer_Load_Profiles.csv")
    profiles=profiles[profiles.interval_index.between(start,start+length-1)]
    prof={(str(r.transformer_id),int(r.interval_index)):r for r in profiles.itertuples(index=False)}
    ac=pd.read_csv(BASE/"Actual_Full_Day_Development"/"Projected_Schedules_Native_AC_Results.csv")
    ac=ac[(ac.case=="candidate")&ac.interval_index.between(start,start+length-1)]
    if len(ac)!=length: raise RuntimeError("Missing native profile timestamp map for requested training interval slice")
    net=pp.from_json(str(ROOT/"18A_Power_Flow_and_Fleet_Capacity_Validation"/"Native_Pandapower_Network.json"))
    ppc=to_ppc(net,init="flat"); lookup=net._pd2ppc_lookups["bus"]
    pf=SparseNativePowerFlow(ppc,net,lookup,device=str(device))
    nd=ROOT/"18_Connected_Electrical_Network"; sim=ROOT/"17_Data_Preprocessing_and_Synchronization"/"Processed_SimBench_Scenario0"
    loads=pd.read_csv(nd/"Selected_Network_Loads.csv");gens=pd.read_csv(nd/"Selected_Network_Generators.csv")
    lp=pd.read_csv(sim/"LoadProfile.csv",sep=";");rp=pd.read_csv(sim/"RESProfile.csv",sep=";")
    lp["dt"]=pd.to_datetime(lp.time,format="%d.%m.%Y %H:%M");rp["dt"]=pd.to_datetime(rp.time,format="%d.%m.%Y %H:%M")
    busnames={str(n):int(i) for i,n in zip(net.bus.index,net.bus.name)}
    stations_by_cluster={str(c):str(clmap.loc[str(c),"station_id"]) for c in cids}
    cluster_transformer=[str(clmap.loc[c,"transformer_id"]) for c in cids]
    tranlocal={t:i for i,t in enumerate(tids)}
    c_ti=np.array([tranlocal[t] for t in cluster_transformer],dtype=np.int64)
    station_bus=[]
    for c in cids:
        sid=stations_by_cluster[c]; native=str(stationmap.loc[sid,"native_bus_id"])
        station_bus.append(int(lookup[busnames[native]]))
    station_bus=torch.tensor(station_bus,dtype=torch.long,device=device)
    # native network transformer branch mapping used by differentiable flow
    trnet=net.trafo[net.trafo.in_service.astype(bool)].copy(); tr_l={str(n):i for i,n in enumerate(trnet.name.astype(str))}
    net_tr_loc=tr_l
    ntix=np.array([tr_l[t] for t in cluster_transformer],dtype=np.int64)
    nrating=torch.tensor(trnet.sn_mva.to_numpy()*1000.,dtype=torch.float64,device=device)
    node_order={t:f.sort_values("node_index").node_id.astype(str).tolist() for t,f in inv.groupby("node_type")}
    model=MaskAwareTypedGraphCandidate(list(node_order),[]).to(device)
    # Relation list is learned from an actual graph interval.
    x0,p0,ei0,ea0=typed_inputs(win,GRAPH,start,dynamic=dyn)
    dyn_f=("ev_cluster","dynamic_connection_availability","charging_station")
    dyn_r=("charging_station","dynamic_connection_availability_reverse","ev_cluster")
    if dyn_f not in ei0: ei0[dyn_f]=torch.empty((2,0),dtype=torch.long);ea0[dyn_f]=torch.empty((0,10),dtype=torch.float32)
    if dyn_r not in ei0: ei0[dyn_r]=torch.empty((2,0),dtype=torch.long);ea0[dyn_r]=torch.empty((0,10),dtype=torch.float32)
    model=MaskAwareTypedGraphCandidate(list(x0),list(ei0)).to(device)
    ck=OBJOUT/"Integrated_Objective_One_Step_Checkpoint.pt"
    ckdata=torch.load(ck,map_location=device,weights_only=False)
    model.load_state_dict(ckdata["model_state_dict"]); model.train()
    cfg=jread(ROOT/"configs"/"Technical_Development_Configuration.json")
    ow=cfg["model"]["objective_weight_proposal"]["full_proposed_vector"]
    pw={k:v for k,v in cfg["model"]["physics_loss_weights"].items() if k in {"SOC","power_balance","transformer","departure_SOC","EV_power","incentive_budget"}}
    prov=jread(OBJOUT/"Integrated_Objective_Normalization_Provenance.json")
    scales={k:float(prov[k]["scale"]) for k in ("grid_loss","generation_cost","transformer_overload","carbon","battery_degradation","EV_revenue","renewables","fairness","physics")}
    bcfg=cfg["battery"];coef=bcfg["coefficients"]
    objective=IntegratedPIGNNObjective(ow,pw,scales,daily_budget=2500.,replacement_cost=float(bcfg["battery_manufacturing_cost_proxy_USD_per_kWh"]),
      k1=float(coef["k1"]),dod_beta=float(coef["beta"]),k2=float(coef["k2_per_C"]),k3=float(coef["k3_fractional_SOH_per_hour"]),k4=float(coef["k4_per_C"]),temp_c=30.,tref_c=float(coef["T_ref_C"]),eta_charge=.908,eta_discharge=.90,dt_h=DT).to(device)
    # Existing matched reference, prices, carbon, and previous realized ledger are training-only.
    ref=pd.read_csv(BASE/"Actual_Execution_Results"/"Matched_Reference_Jan1"/"Corrected_NoV2G_Reference_Dispatch.csv")
    evcluster=pd.read_csv(FLEETDIR/"EV_Cluster_Mapping.csv",usecols=["synthetic_ev_id","EV_cluster_id"]).rename(columns={"synthetic_ev_id":"ev_id"})
    ref=ref.merge(evcluster,on="ev_id",how="left",validate="many_to_one");ref["EV_cluster_id"]=ref.EV_cluster_id.astype(str)
    ledger=pd.read_csv(BASE/"Actual_Full_Day_Development"/"Actual_Exploratory_Economic_Ledger.csv")
    price=pd.read_csv(ROOT/"17_Data_Preprocessing_and_Synchronization"/"Processed_CAISO_SP15_Prices_2025.csv");price["ts"]=pd.to_datetime(price.interval_start_utc,utc=True)
    ci=pd.read_csv(ROOT/"17_Data_Preprocessing_and_Synchronization"/"Processed_Carbon_Intensity_2025.csv");ci["ts"]=pd.to_datetime(ci.interval_start_utc,utc=True)
    evtraj["EV_cluster_id"]=evtraj.EV_cluster_id.astype(str)
    engine=initialize_engine(fleet,evtraj,start)
    opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.00001)
    return locals()

def run_slice(start,length,device="cuda:0",pilot=True,evaluation=False):
    # Libraries and the 96-step graph window are resident in this isolated process;
    # activation checkpointing and per-interval tensor release are used below.
    avail=need_ram(.25); run_id=f"{DAY.replace('-','')}_i{start}_n{length}_{int(time.time())}"
    _tprep=time.perf_counter();ctx=prepare(start,length,torch.device(device),run_id); L=ctx
    profile_times={"context_reference_and_static_prepare_seconds":time.perf_counter()-_tprep,"graph_interval_loading_seconds":0.,"neural_forward_seconds":0.,"electrical_fixedpoint_seconds":0.,"projection_seconds":0.,"individual_state_update_seconds":0.,"objective_seconds":0.,"backward_seconds":0.,"optimizer_update_seconds":0.,"interval_journal_seconds":0.,"checkpoint_serialization_seconds":0.}
    model,objective,opt=ctx["model"],ctx["objective"],ctx["opt"]
    win,dyn=ctx["win"],ctx["dyn"]; cids=ctx["cids"]; device=torch.device(device)
    cluster_idx={c:i for i,c in enumerate(cids)}; trans_idx=ctx["tranlocal"]
    cst=ctx["cst"];evtraj=ctx["evtraj"];fleet=ctx["fleet"].set_index(ctx["fleet"].synthetic_ev_id.astype(str),drop=False)
    mapping=ctx["clmap"]; station_bus=ctx["station_bus"];pf=ctx["pf"]
    # Differentiable predicted aggregate state is intentionally not detached across time.
    cfirst=cst[cst.interval_index.eq(start)].set_index("EV_cluster_id").reindex(cids)
    soc_roll=torch.tensor(cfirst.capacity_weighted_SOC_pre_dispatch.fillna(.5).to_numpy(),dtype=torch.float32,device=device)
    realized_engine=ctx["engine"]
    # Predicted incentive budget is differentiable; realized incentive accounting
    # follows projected discharge in a separate scalar ledger.
    budget_pred_roll=torch.tensor(2500.0,dtype=torch.float32,device=device)
    budget_realized=2500.0
    # initialize current persistent state from actual prior trajectory; projected state thereafter is separate.
    loss_terms=[]; records=[]; projected=[]; raw_objectives=[]; pred_history=[]
    if not evaluation:opt.zero_grad(set_to_none=True)
    if device.type=="cuda": torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
    run_t=time.perf_counter(); p0=psutil.Process();peak_rss=p0.memory_info().rss
    for k in range(start,start+length):
        projected_start=len(projected)
        if need_ram(.20)<.20: raise MemoryError("Memory guard before interval")
        _t=time.perf_counter();x,p,ei,ea=typed_inputs(win,GRAPH,k,dynamic=dyn);profile_times["graph_interval_loading_seconds"]+=time.perf_counter()-_t
        x={a:b.to(device) for a,b in x.items()};p={a:b.to(device) for a,b in p.items()};ei={a:b.to(device) for a,b in ei.items()};ea={a:b.to(device) for a,b in ea.items()}
        c=cst[cst.interval_index.eq(k)].set_index("EV_cluster_id").reindex(cids)
        if c.connected_EV_count_pre_dispatch.isna().any(): raise RuntimeError(f"Cluster-state coverage missing at interval {k}")
        active=evtraj[evtraj.interval_index.eq(k)].copy();active["synthetic_ev_id"]=active.synthetic_ev_id.astype(str);active["session_id"]=active.session_id.astype(str)
        # Dynamic dispatch channels are lagged realized actions only; future
        # placeholder values from the prepared graph are replaced at runtime.
        prev_charge=np.zeros(len(cids),dtype=np.float32);prev_discharge=np.zeros(len(cids),dtype=np.float32)
        for evs in realized_engine.states.values():
            j=cluster_idx.get(str(evs.cluster_id))
            if j is not None:
                prev_charge[j]+=float(evs.last_p_charge_grid_kw);prev_discharge[j]+=float(evs.last_p_discharge_grid_kw)
        x["ev_cluster"][:,14]=torch.as_tensor(prev_charge,device=device,dtype=x["ev_cluster"].dtype)
        x["ev_cluster"][:,15]=torch.as_tensor(prev_discharge,device=device,dtype=x["ev_cluster"].dtype)
        connected=torch.tensor(c.connected_EV_count_pre_dispatch.fillna(0).to_numpy()>0,device=device)
        eligible=torch.tensor(c.available_eligible_EV_count_pre_dispatch.fillna(0).to_numpy()>0,device=device)
        cap=torch.tensor(np.maximum(c.connected_battery_capacity_kWh.fillna(0).to_numpy(),1e-6),dtype=torch.float32,device=device)
        allcap=torch.tensor(c.all_member_battery_capacity_kWh.fillna(0).to_numpy(),dtype=torch.float32,device=device)
        chcap=torch.tensor(c.available_charge_power_interval_avg_kW.fillna(0).to_numpy(),dtype=torch.float32,device=device)
        discap=torch.tensor(c.available_discharge_power_interval_avg_kW.fillna(0).to_numpy(),dtype=torch.float32,device=device)
        overlap=(active.groupby("EV_cluster_id").overlap_hours.mean().reindex(cids).fillna(0).to_numpy(float))
        rem=c.minimum_remaining_connection_hours.replace([np.inf,-np.inf],np.nan).fillna(0).to_numpy(float)
        # Feed only current/previously predicted state. Channel 13 is SOC; 14/15 are previous realized powers.
        x["ev_cluster"][:,13]=soc_roll
        # Dynamic physical residual embeddings are current state, with explicit masks.
        psi={t:torch.zeros((xx.shape[0],4),dtype=xx.dtype,device=device) for t,xx in x.items()}
        pav={t:torch.zeros_like(v,dtype=torch.bool) for t,v in psi.items()}; pap={t:torch.zeros_like(v,dtype=torch.bool) for t,v in psi.items()}
        pav["ev_cluster"][:,0]=connected;pap["ev_cluster"][:,0]=True
        # Current native profile timestamp; build interval-specific nodal injections.
        acrow=ctx["ac"].loc[ctx["ac"].interval_index.eq(k)].iloc[0]; nts=pd.Timestamp(acrow.native_profile_timestamp)
        lr=ctx["lp"].loc[ctx["lp"].dt.eq(nts)].iloc[0]; rr=ctx["rp"].loc[ctx["rp"].dt.eq(nts)].iloc[0]
        net=ctx["net"]; lookup=ctx["lookup"]; busnames=ctx["busnames"]
        bp=np.zeros(pf.n);bq=np.zeros(pf.n)
        for r in ctx["loads"].itertuples():
            ix=int(lookup[busnames[str(r.node)]]);bp[ix]-=float(r.pLoad_MW)*float(lr[str(r.profile)+"_pload"]);bq[ix]-=float(r.qLoad_Mvar)*float(lr[str(r.profile)+"_qload"])
        gb=[];gp=[]
        for r in ctx["gens"].itertuples():
            ix=int(lookup[busnames[str(r.node)]]);val=float(r.pRES)*float(rr[str(r.profile)]);bp[ix]+=val;bq[ix]+=float(r.qRES);gb.append(ix);gp.append(val)
        renewable=float(sum(gp));gbt=torch.tensor(gb,dtype=torch.long,device=device);gpt=torch.tensor(gp,dtype=torch.float64,device=device)
        pbase=torch.tensor(bp,dtype=torch.float64,device=device);qbase=torch.tensor(bq,dtype=torch.float64,device=device)
        def network_evaluator(netkw,used_mw):
            _tpf=time.perf_counter()
            inj=torch.zeros_like(pbase).index_add(0,station_bus,-netkw.to(torch.float64)/1000.)
            if renewable>0:
                curt=(torch.as_tensor(renewable,dtype=torch.float64,device=device)-used_mw.to(torch.float64)).clamp(0,renewable)
                rdelta=torch.zeros_like(pbase).index_add(0,gbt,-gpt/renewable*curt)
            else:rdelta=torch.zeros_like(pbase)
            flow=pf.solve_sparse_fixedpoint(pbase+inj+rdelta,qbase,max_iter=30,damping=.5,tol=1e-8)
            a,b=pf.trafo_slice;app=torch.maximum(flow["Sf_MVA"][a:b].abs(),flow["St_MVA"][a:b].abs())*1000.
            profile_times["electrical_fixedpoint_seconds"]+=time.perf_counter()-_tpf
            return {"total_loss_mw":flow["total_branch_loss_MW"],"grid_import_mw":flow["slack_injection_MVA"].real,
                    "transformer_apparent_kva":app,"line_loss_mw":flow["line_loss_MW"],"transformer_loss_mw":flow["transformer_loss_MW"],"converged":flow["converged"]}
        tp=np.zeros(len(ctx["tids"]));tq=np.zeros_like(tp);rating=np.zeros_like(tp)
        for j,t in enumerate(ctx["tids"]):
            pr=ctx["prof"].get((t,k))
            if pr is None: raise RuntimeError(f"Native transformer profile missing {t} interval {k}")
            tp[j]=pr.P_MW*1000;tq[j]=pr.Q_Mvar*1000;rating[j]=pr.rated_MVA*1000
        tbasep=torch.tensor(tp,dtype=torch.float32,device=device);tbaseq=torch.tensor(tq,dtype=torch.float32,device=device);trating=torch.tensor(rating,dtype=torch.float32,device=device)
        time_utc=pd.Timestamp(DAY,tz="UTC")+pd.Timedelta(minutes=15*k)
        price=float(ctx["price"].loc[ctx["price"].ts.eq(time_utc),"price_usd_per_kwh"].iloc[0]);carbon=float(ctx["ci"].loc[ctx["ci"].ts.eq(time_utc),"carbon_intensity_tonnes_per_mwh"].iloc[0]);cmax=float(ctx["ci"].carbon_intensity_tonnes_per_mwh.max())
        reference=ctx["ref"];rg=reference[reference.interval_index.eq(k)].merge(ctx["evcluster"],on="ev_id",how="left",validate="many_to_one",suffixes=("_source","_map"))
        cluster_col="EV_cluster_id_source" if "EV_cluster_id_source" in rg.columns else "EV_cluster_id_map"
        rg["EV_cluster_id"]=rg[cluster_col].astype(str);refkw=rg.groupby("EV_cluster_id").grid_charge_kWh.sum().div(DT).reindex(cids).fillna(0).to_numpy(float)
        demandvals=[]
        for _,row in ctx["lp"].loc[ctx["lp"].dt.dt.date.eq(nts.date())].iterrows(): demandvals.append(sum(float(z.pLoad_MW)*float(row[str(z.profile)+"_pload"]) for z in ctx["loads"].itertuples())*1000)
        transformer_idx=torch.tensor([trans_idx[str(mapping.loc[c,"transformer_id"])] for c in cids],device=device)
        network_tix=torch.tensor([ctx["net_tr_loc"][str(mapping.loc[c,"transformer_id"])] for c in cids],device=device)
        physical={"charge_capacity_kw":chcap,"discharge_capacity_kw":discap,"connected":connected,"v2g_eligible":eligible,
          "capacity_kwh":cap,"calendar_capacity_kwh":allcap,"soc":soc_roll,"soc_min":torch.full_like(soc_roll,.2),"soc_max":torch.full_like(soc_roll,.8),
          "overlap_h":torch.tensor(overlap,dtype=torch.float32,device=device),"remaining_connection_h":torch.tensor(rem,dtype=torch.float32,device=device),
          "departure_mask":connected & torch.tensor(rem<=DT+1e-9,device=device),"departure_target_soc":torch.full_like(soc_roll,.8),"cluster_transformer_index":transformer_idx,
          "transformer_base_p_kw":tbasep,"transformer_base_q_kvar":tbaseq,"transformer_rating_kva":trating,
          "network_transformer_rating_kva":ctx["nrating"],"network_transformer_index":network_tix,
          "base_demand_mw":torch.tensor(max(0.,-bp.sum()+renewable),dtype=torch.float64,device=device),"renewable_available_mw":torch.tensor(renewable,dtype=torch.float64,device=device),
          "carbon_intensity_t_per_mwh":torch.tensor(carbon,dtype=torch.float64,device=device),"carbon_max_t_per_mwh":torch.tensor(cmax,dtype=torch.float64,device=device),
          "wholesale_price_usd_kwh":torch.tensor(price,dtype=torch.float64,device=device),"retail_price_usd_kwh":torch.tensor(.1158,dtype=torch.float64,device=device),
          "reference_charge_kw":torch.tensor(refkw,dtype=torch.float32,device=device),"registered_ev_count":torch.tensor([float(mapping.loc[c,"registered_EV_count"]) if "registered_EV_count" in mapping.columns else 100. for c in cids],dtype=torch.float32,device=device),
          "network_evaluator":network_evaluator,"system_peak_kw":torch.tensor(max(demandvals),dtype=torch.float64,device=device),"system_valley_kw":torch.tensor(min(demandvals),dtype=torch.float64,device=device),
          "peak_system_kw":torch.tensor(max(demandvals),dtype=torch.float64,device=device),"budget_remaining_usd":budget_pred_roll,
          "balance_scale_mw":torch.tensor(max(0.1,-bp.sum()),dtype=torch.float64,device=device),"renewable_scale_mwh":torch.tensor(max(renewable*DT,1e-8),dtype=torch.float64,device=device)}
        # Current physical state embedding available to this decision only.
        psi["ev_cluster"][:,0]=(torch.relu(.2-soc_roll)+torch.relu(soc_roll-.8));pap["ev_cluster"][:,0]=True;pav["ev_cluster"][:,0]=connected
        tr_ratio=torch.sqrt(tbasep.square()+tbaseq.square())/trating.clamp_min(1.)
        psi["transformer"][:,1]=torch.relu(tr_ratio-1.);pap["transformer"][:,1]=True;pav["transformer"][:,1]=True
        # Activation checkpointing stores sparse topology by reference and recomputes neural activations.
        model_time=float(k*DT)
        xkeys=list(x)
        def nn_forward(*xs,_p=p,_ei=ei,_ea=ea,_psi=psi,_pav=pav,_pap=pap,_ti=transformer_idx,_time=model_time,_carbon=float(carbon),_price=float(price)):
            xd={name:z for name,z in zip(xkeys,xs)}
            out=model(xd,_p,_ei,_ea,torch.tensor(_time,dtype=torch.float32,device=device),_psi,_pav,_pap,_ti,_carbon,_price)
            return out["ev_raw"],out["incentive_raw"]
        _tnn=time.perf_counter()
        if evaluation:
            with torch.no_grad():pred_ev,pred_inc=checkpoint(nn_forward,*(x[z] for z in xkeys),use_reentrant=False)
        else:pred_ev,pred_inc=checkpoint(nn_forward,*(x[z] for z in xkeys),use_reentrant=False)
        profile_times["neural_forward_seconds"]+=time.perf_counter()-_tnn
        _tobj=time.perf_counter()
        if evaluation:
            with torch.no_grad():result=objective({"ev_raw":pred_ev,"incentive_raw":pred_inc},physical)
        else:result=objective({"ev_raw":pred_ev,"incentive_raw":pred_inc},physical)
        profile_times["objective_seconds"]+=time.perf_counter()-_tobj
        if not all(bool(v.all()) for v in result["numerical_validity"].values()): raise FloatingPointError(f"Nonfinite objective at interval {k}")
        loss_terms.append(result["total_loss"])
        pred_history.append((k,pred_ev,bool(connected.any().item())))
        budget_pred_roll=(budget_pred_roll-result["incentive_payment_usd"].sum()).clamp_min(0.)
        raw_objectives.append({"interval_index":k,**{n:float(v.detach().cpu()) for n,v in result["raw_components"].items()},"total_loss":float(result["total_loss"].detach().cpu()),"renewable_applicable":bool(result["applicability_masks"]["renewables"].item()),"soc_residual":float(result["physics_residuals"]["SOC"].detach().cpu()),"departure_residual":float(result["physics_residuals"]["departure_SOC"].detach().cpu()),"ev_power_residual":float(result["physics_residuals"]["EV_power"].detach().cpu()),"power_balance_residual":float(result["physics_residuals"]["power_balance"].detach().cpu())})
        # Predicted differentiable state continues without detach.
        soc_roll=result["soc_next"]
        # Realized projected state is a separate, non-differentiable branch.
        if len(active):
            bimap=load_bidi_for_sessions(active.session_id.unique())
            active["bidirectional_port_compatible"]=active.session_id.map(bimap).fillna(False).astype(bool)
            eids=active.synthetic_ev_id.tolist(); n=len(active)
            raw_np=pred_ev.detach().cpu().numpy(); idx=np.array([cluster_idx[str(c)] for c in active.EV_cluster_id],dtype=int)
            reqc=np.array([float(fleet.loc[e].max_charge_kW)/(1+math.exp(-float(np.clip(raw_np[idx[i],0],-50,50)))) for i,e in enumerate(eids)])
            reqd=np.array([float(fleet.loc[e].max_discharge_kW)/(1+math.exp(-float(np.clip(raw_np[idx[i],1],-50,50)))) for i,e in enumerate(eids)])
            reqc=np.minimum(reqc,np.array([float(fleet.loc[e].max_charge_kW) for e in eids]));reqd=np.minimum(reqd,np.array([float(fleet.loc[e].max_discharge_kW) for e in eids]))
            bidi=active.bidirectional_port_compatible.to_numpy(bool)&np.array([bool(fleet.loc[e].V2G_eligible) for e in eids])
            # Deterministic fixed-mode mapping; explicit reconstruction, projection still handles coupled limits.
            discharge=(bidi)&(reqd>reqc);pc=np.where(discharge,0.,reqc);pd_=np.where(discharge,reqd,0.)
            tf_ids=sorted(active.transformer_id.astype(str).unique());tfix={v:i for i,v in enumerate(tf_ids)};st_ids=sorted(active.station_id.astype(str).unique());six={v:i for i,v in enumerate(st_ids)}
            # Check actual UTC connector occupancy before using the projection
            # API. The API treats all requests in a quarter-hour as simultaneous;
            # sessions can instead use the same station sequentially inside it.
            # Validate exact concurrency, then use virtual one-port request IDs
            # for the solver guard; transformer constraints remain shared.
            event_frame=active.copy();event_frame["_bidi"]=bidi
            station_caps=ctx["stationmap"]
            for sid,sg in event_frame.groupby("station_id",sort=False):
                events=[]
                for rr in sg.to_dict("records"):
                    aa=max(pd.Timestamp(rr["arrival_utc"]),time_utc);bb=min(pd.Timestamp(rr["departure_utc"]),time_utc+pd.Timedelta(minutes=15))
                    if bb<=aa:continue
                    events.extend([(aa,1,bool(rr["_bidi"])),(bb,-1,bool(rr["_bidi"]))])
                total=bcount=peak_total=peak_bidi=0
                for _,delta,is_bidi in sorted(events,key=lambda z:(z[0],z[1])):
                    total+=delta;peak_total=max(peak_total,total)
                    if is_bidi:bcount+=delta;peak_bidi=max(peak_bidi,bcount)
                ports=int(station_caps.loc[str(sid),"ports"]);bidi_ports=int(station_caps.loc[str(sid),"bidirectional_ports_assumed"])
                if peak_total>ports or peak_bidi>bidi_ports:
                    raise RuntimeError(f"Exact station connector occupancy infeasible at {sid}: total={peak_total}/{ports}, bidi={peak_bidi}/{bidi_ports}")
            for port,pg in active.dropna(subset=["port_id"]).groupby("port_id"):
                q=pg.assign(_a=pd.to_datetime(pg.arrival_utc,utc=True),_b=pd.to_datetime(pg.departure_utc,utc=True)).sort_values("_a")
                if len(q)>1 and bool((q._a.iloc[1:].reset_index(drop=True)<q._b.iloc[:-1].reset_index(drop=True)).any()):
                    raise RuntimeError(f"Assigned connector collision on port {port} at {time_utc}")
            lim=np.zeros((len(tf_ids),1))
            for tid,j in tfix.items():
                pr=ctx["prof"].get((tid,k)); ifmissing=pr is None
                if ifmissing: raise RuntimeError(f"No transformer P/Q profile for projection {tid} at {k}")
                rat=float(ctx["capmap"].loc[tid].sR)*1000.;lim[j,0]=max(0.,math.sqrt(max(0.,rat**2-(pr.Q_Mvar*1000.)**2))-pr.P_MW*1000.)
            N=len(active); over=active.overlap_hours.to_numpy(float)
            proj=ProjectionInput(initial_soc=np.array([realized_engine.states[e].soc for e in eids]),capacity_kwh=np.array([float(fleet.loc[e].battery_capacity_kWh) for e in eids]),
              eta_charge=np.array([float(fleet.loc[e].charge_efficiency) for e in eids]),eta_discharge=np.array([float(fleet.loc[e].discharge_efficiency) for e in eids]),
              p_charge_max_kw=pc,p_discharge_max_kw=pd_,connected=np.ones((N,1),bool),v2g_eligible=bidi,overlap_h=over.reshape(N,1),
              soc_min=np.array([float(fleet.loc[e].minimum_SOC) for e in eids]),soc_max=np.array([float(fleet.loc[e].maximum_SOC) for e in eids]),
              soc_target=np.array([float(fleet.loc[e].departure_SOC_target) if pd.Timestamp(active.iloc[i].departure_utc)<=time_utc+pd.Timedelta(minutes=15) else realized_engine.states[e].soc for i,e in enumerate(eids)]),
              daily_discharge_kwh=np.array([max(0.,float(fleet.loc[e].daily_grid_discharge_limit_kWh)-realized_engine.states[e].daily_discharge_grid_kwh)/float(fleet.loc[e].discharge_efficiency) for e in eids]),
              transformer_index=np.array([tfix[str(v)] for v in active.transformer_id]),transformer_net_import_limit_kw=lim,
              request_charge_weight=np.where(pc>0,1.,0.).reshape(N,1),request_discharge_weight=np.where(pd_>0,1.,0.).reshape(N,1),
              station_index=np.arange(N),station_port_count=np.ones(N,dtype=int))
            _tproj=time.perf_counter();solution=solve_sparse_projection(proj,mip_gap=1e-6,time_limit=10.);profile_times["projection_seconds"]+=time.perf_counter()-_tproj
            if not solution["success"]: raise RuntimeError(f"Projection failed interval {k}: {solution['status']}")
            start_dt=(pd.Timestamp(DAY,tz="UTC")+pd.Timedelta(minutes=15*k)).to_pydatetime()
            ar=[];dispatch={}
            for i,r in enumerate(active.to_dict("records")):
                sid=str(r["session_id"]);dispatch[sid]={"p_charge_grid_kw":float(solution["p_charge_kw"][i,0]),"p_discharge_grid_kw":float(solution["p_discharge_kw"][i,0])}
                ar.append({"synthetic_ev_id":str(r["synthetic_ev_id"]),"session_id":sid,"arrival_utc":r["arrival_utc"],"departure_utc":r["departure_utc"],"assigned":True,"bidirectional_port_compatible":bool(r["bidirectional_port_compatible"])})
            _tstate=time.perf_counter();observed=realized_engine.step(start_dt,DT,ar,dispatch);profile_times["individual_state_update_seconds"]+=time.perf_counter()-_tstate
            rejected=[z for z in observed if not z["accepted"]]
            if rejected:
                # Independent state validation is authoritative. Do not clip SOC
                # or count rejected energy as served: zero the realized command
                # and retain it in an explicit rejection ledger. The optimizer
                # solution remains unchanged in its solver artifact.
                rejection_path=OUT/f"Rejected_Dispatch_{DAY}_interval_{k}.csv"
                pd.DataFrame(rejected).to_csv(rejection_path,index=False)
                rejected_ids={str(z.get("session_id")) for z in rejected}
                for sid in rejected_ids:
                    if sid in dispatch:
                        dispatch[sid]={"p_charge_grid_kw":0.0,"p_discharge_grid_kw":0.0}
                # Removing rejected charging/export changes transformer import.
                # Recheck the shared fixed-Q screen before accepting the interval.
                accepted_import=np.zeros(len(tf_ids),dtype=float)
                for i,r in enumerate(active.to_dict("records")):
                    sid=str(r["session_id"]);ti=tfix[str(r["transformer_id"])]
                    accepted_import[ti]+=(dispatch[sid]["p_charge_grid_kw"]-dispatch[sid]["p_discharge_grid_kw"])*float(r["overlap_hours"])/DT
                violated=[]
                for tid,j in tfix.items():
                    pr=ctx["prof"].get((tid,k));rat=float(ctx["capmap"].loc[tid].sR)*1000.
                    lim_j=max(0.,math.sqrt(max(0.,rat**2-(pr.Q_Mvar*1000.)**2))-pr.P_MW*1000.)
                    if accepted_import[j]>lim_j+1e-6:violated.append((tid,float(accepted_import[j]),float(lim_j)))
                if violated:
                    raise RuntimeError(f"Rejected-action fallback violates shared transformer screen at interval {k}: {violated[:3]}")
            # Realized incentive ledger is updated from accepted projected export.
            realized_rates=(.15*torch.sigmoid(pred_inc.detach())).cpu().numpy()
            rates_by_cluster={cids[i]:float(realized_rates[i]) for i in range(len(cids))}
            pays=[]
            for i,r in enumerate(active.to_dict("records")):
                sid=str(r["session_id"]);ev=str(r["synthetic_ev_id"]);c=str(r["EV_cluster_id"]);dkw=dispatch[sid]["p_discharge_grid_kw"]
                # Incentives are paid only on accepted projected discharge.
                pays.append((rates_by_cluster[c]*dkw*float(r["overlap_hours"]),i))
            pay_scale=min(1.0,budget_realized/max(sum(z[0] for z in pays),1e-12))
            for pay,i in pays:
                r=active.iloc[i];sid=str(r.session_id);ev=str(r.synthetic_ev_id);soc_after=realized_engine.states[ev].soc
                projected.append({"interval_index":k,"session_id":sid,"ev_id":ev,"charge_kw":dispatch[sid]["p_charge_grid_kw"],"discharge_kw":dispatch[sid]["p_discharge_grid_kw"],"realized_SOC_after":soc_after,"realized_incentive_payment_usd":pay*pay_scale,"remaining_daily_budget_usd":budget_realized-pay*pay_scale,"solver_status":solution["status"],"state_engine_accepted":sid not in rejected_ids if rejected else True,"projection_gradient":False})
            budget_realized=max(0.,budget_realized-sum(z[0] for z in pays)*pay_scale)
        else:
            start_dt=(pd.Timestamp(DAY,tz="UTC")+pd.Timedelta(minutes=15*k)).to_pydatetime();_tstate=time.perf_counter();realized_engine.step(start_dt,DT,[],{});profile_times["individual_state_update_seconds"]+=time.perf_counter()-_tstate
        records.append({"interval_index":k,"timestamp_utc":str(time_utc),"connected_evs":int(len(active)),"input_state_soc_mean":float(physical["soc"].mean().detach().cpu()),"predicted_soc_mean":float(soc_roll.mean().detach().cpu()),"raw_charge_fraction_mean":float(pred_ev[:,0].mean().detach().cpu()),"raw_discharge_fraction_mean":float(pred_ev[:,1].mean().detach().cpu()),"raw_incentive_logit_mean":float(pred_inc.mean().detach().cpu()),"previous_realized_charge_kW":float(prev_charge.sum()),"previous_realized_discharge_kW":float(prev_discharge.sum()),"predicted_budget_remaining_usd":float(budget_pred_roll.detach().cpu()),"realized_budget_remaining_usd":budget_realized,"interval_input_hash":hashlib.sha256(x["ev_cluster"].detach().cpu().numpy().tobytes()).hexdigest(),"network_fixedpoint_converged":bool(result["network_output"].get("converged",False))})
        # Journal each completed interval without detaching the live BPTT graph.
        _tjournal=time.perf_counter()
        for rows_,name in (([raw_objectives[-1]],f"Objective_History_{run_id}.csv"),([records[-1]],f"Interval_Execution_{run_id}.csv")):
            path=OUT/name;pd.DataFrame(rows_).to_csv(path,index=False,mode="a",header=not path.exists())
        if len(projected)>projected_start:
            ppath=OUT/f"Realized_Projected_State_{run_id}.csv";pd.DataFrame(projected[projected_start:]).to_csv(ppath,index=False,mode="a",header=not ppath.exists())
            # Projected records are already durably journaled for this interval.
            # Keeping every per-EV dictionary until the end of the day causes
            # avoidable host-RAM growth without contributing to BPTT or any
            # subsequent calculation.
            projected.clear()
        profile_times["interval_journal_seconds"]+=time.perf_counter()-_tjournal
        if (k-start+1)%8==0 and getattr(sys.modules[__name__],"ENABLE_INTERVAL_RECOVERY",True):
            _tck=time.perf_counter()
            partial=OUT/f"Partial_Recovery_{run_id}.pt";tmp=partial.with_suffix(".tmp")
            torch.save({"model_state_dict":model.state_dict(),"optimizer_state_dict":opt.state_dict(),"date":DAY,"start_interval":start,"last_completed_interval":k,"run_length":length,"training_only":True,"recovery_boundary_only":True,"predicted_soc_snapshot":soc_roll.detach().cpu(),"realized_ev_soc":{e:s.soc for e,s in realized_engine.states.items() if s.last_update_utc is not None}},tmp)
            os.replace(tmp,partial)
            write_json(OUT/f"Partial_Recovery_{run_id}.json",{"status":"RESUMABLE_PARTIAL_PILOT_BOUNDARY","last_completed_interval":k,"next_interval":k+1,"note":"Recovery checkpoint is a restart boundary; restoring it begins a new gradient horizon. It does not claim exact continuation of the prior autograd graph."})
            profile_times["checkpoint_serialization_seconds"]+=time.perf_counter()-_tck
        peak_rss=max(peak_rss,p0.memory_info().rss);del x,p,ei,ea,active,psi,pav,pap,physical,pred_ev,pred_inc,result
        print(f"interval={k} connected={records[-1]['connected_evs']} loss={raw_objectives[-1]['total_loss']:.6g} freeRAM={psutil.virtual_memory().available/1024**3:.3f}GiB gpu={torch.cuda.memory_allocated(device)/1024**3 if device.type=='cuda' else 0:.3f}GiB",flush=True)
        gc.collect()
    # Directly test whether the final interval loss depends on the earliest active
    # predicted action through the recurrent SOC state (not only through shared weights).
    active_hist=[entry for entry in pred_history[:-1] if entry[2]] if not evaluation else []
    crossgrad_norm=None
    if active_hist:
        cg=torch.autograd.grad(loss_terms[-1],active_hist[0][1],retain_graph=True,allow_unused=True)[0]
        crossgrad_norm=float(cg.norm().detach().cpu()) if cg is not None else 0.
        # A connected derivative may be exactly zero when the later loss is
        # locally insensitive (for example, an inactive hinge penalty). Only
        # None means autograd found no path. Keep the value and norm for audit;
        # parameter-gradient checks below still require a finite nonzero total
        # training gradient before optimizer.step().
        if cg is None:
            raise RuntimeError("Later interval loss is disconnected from earlier active prediction")
        if not torch.isfinite(cg).all() or not math.isfinite(crossgrad_norm):
            raise FloatingPointError("Nonfinite temporal gradient to earlier active prediction")
    # True BPTT within this contiguous pilot: recurrent SOC graph was not detached.
    total=torch.stack(loss_terms).mean()
    if not torch.isfinite(total): raise FloatingPointError("Nonfinite temporal objective")
    if evaluation:
        gradnorm=None;delta=None
    else:
        _tbwd=time.perf_counter();total.backward();profile_times["backward_seconds"]+=time.perf_counter()-_tbwd
        grads=[p.grad for p in model.parameters() if p.grad is not None]
        if not grads or not all(torch.isfinite(g).all() for g in grads): raise FloatingPointError("Temporal gradient missing or nonfinite")
        gradnorm=float(torch.sqrt(sum(g.detach().double().square().sum() for g in grads)).cpu())
        if gradnorm<=1e-12: raise RuntimeError("Temporal pilot has no data-loss gradient; optimizer weight decay alone is not a training update")
        before={n:v.detach().clone() for n,v in model.state_dict().items()};_topt=time.perf_counter();opt.step();profile_times["optimizer_update_seconds"]+=time.perf_counter()-_topt
        delta=float(torch.sqrt(sum((model.state_dict()[n]-before[n]).double().square().sum() for n in before)).cpu())
        if delta<=0:raise RuntimeError("Temporal pilot has no parameter update")
    torch.cuda.synchronize() if device.type=="cuda" else None
    elapsed=time.perf_counter()-run_t
    ckpt=None
    if not evaluation:
        ckpt=OUT/f"Temporal_Training_{run_id}.pt"
        _tck=time.perf_counter();torch.save({"model_state_dict":model.state_dict(),"optimizer_state_dict":opt.state_dict(),"date":DAY,"start_interval":start,"length":length,"last_interval":start+length-1,"training_only":True,"predicted_soc_not_detached":True,"activation_checkpointing":True,"optimizer_steps":1,"objective_weights":ctx["objective"].objective_weights},ckpt);profile_times["checkpoint_serialization_seconds"]+=time.perf_counter()-_tck
    pd.DataFrame(raw_objectives).to_csv(OUT/f"Objective_History_{run_id}.csv",index=False)
    if projected:pd.DataFrame(projected).to_csv(OUT/f"Realized_Projected_State_{run_id}.csv",index=False)
    pd.DataFrame(records).to_csv(OUT/f"Interval_Execution_{run_id}.csv",index=False)
    pd.DataFrame([{"run_id":run_id,"training_date":DAY,"interval_count":length,**profile_times}]).to_csv(OUT/f"Runtime_Profile_{run_id}.csv",index=False)
    status={"run_id":run_id,"status":"PASS_TEMPORAL_EVALUATION" if evaluation else "PASS_TEMPORAL_TRAINING_PILOT","training_date":DAY,"partition":"validation" if evaluation else "train","start_interval":start,"intervals_completed":length,"consecutive":True,"objective_components":9,"objective_values_finite":True,"gradient_norm":gradnorm,"cross_interval_gradient_norm_from_earliest_active_prediction":crossgrad_norm,"cross_interval_gradient_verified":bool(crossgrad_norm is not None and crossgrad_norm>0) if not evaluation else None,"parameter_update_l2_norm":delta,"optimizer_updated":False if evaluation else True,"backward_executed":False if evaluation else True,"runtime_seconds":elapsed,"runtime_per_interval_seconds":elapsed/length,"runtime_profile_seconds":profile_times,"available_ram_before_gib":avail,"peak_process_rss_gib":peak_rss/1024**3,"gpu_peak_allocated_gib":torch.cuda.max_memory_allocated(device)/1024**3 if device.type=="cuda" else 0,"gpu_peak_reserved_gib":torch.cuda.max_memory_reserved(device)/1024**3 if device.type=="cuda" else 0,"different_interval_input_hashes":len(set(r["interval_input_hash"] for r in records)),"actual_projected_intervals":len(records),"projected_state_is_separate":True,"projection_gradient":False,"prediction_state_bptt":not evaluation,"checkpoint":str(ckpt) if ckpt else None,"completed_epoch":False,"limitations":["cluster-level differentiable SOC state is a reconstruction; realized individual SOC is separately advanced by the existing state engine","one-step sparse projection does not establish voltage/branch coupled feasibility","training objective uses the unapproved exploratory incentive, renewable control, calendar mapping, and battery assumptions"]}
    write_json(OUT/f"Temporal_Training_Status_{run_id}.json",status)
    return status

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--start",type=int,default=89);ap.add_argument("--length",type=int,default=2);ap.add_argument("--device",default="cuda:0" if torch.cuda.is_available() else "cpu");ap.add_argument("--auto-escalate",action="store_true")
    a=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if Path(sys.executable).resolve()!=ENV_PY.resolve(): raise RuntimeError(f"Wrong interpreter: {sys.executable}")
    schedule=[(89,2),(89,4),(80,16),(0,96)] if a.auto_escalate else [(a.start,a.length)]
    results=[]
    for start,n in schedule:
        try:
            if n>96-start: raise ValueError("Requested consecutive slice exceeds the Jan-1 training window")
            result=run_slice(start,n,a.device);results.append(result);print(json.dumps(result),flush=True)
        except (MemoryError,torch.cuda.OutOfMemoryError) as e:
            if torch.cuda.is_available():torch.cuda.empty_cache()
            result={"status":"BLOCKED_MEMORY_GUARD","training_date":DAY,"start_interval":start,"requested_intervals":n,"error":repr(e),"completed_prior_pilots":results};write_json(OUT/f"Temporal_Training_Memory_Block_{DAY}_n{n}.json",result);print(json.dumps(result),flush=True);break
        except Exception as e:
            result={"status":"FAILED_PILOT","training_date":DAY,"start_interval":start,"requested_intervals":n,"error":repr(e),"completed_prior_pilots":results};write_json(OUT/f"Temporal_Training_Failure_{DAY}_n{n}.json",result);raise

if __name__=="__main__": main()
