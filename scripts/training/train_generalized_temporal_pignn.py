"""Generalized training-window runner around the verified recurrent trainer.

This adapter keeps the existing nine-term objective, typed network, BPTT,
activation checkpointing, and non-differentiable projection implementation.
Only permitted training windows are accepted by its context builder.
"""
from __future__ import annotations
import argparse, gc, json, math, time, hashlib, random, shutil, os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import train_temporal_pignn as base
from training_window_context_builder import build_training_window_context, permitted_training_dates

ROOT=base.ROOT; OUT=base.OUT
_static={}; _resume={"checkpoint":OUT/"Latest_Model_Checkpoint.pt","optimizer":None}
CONFIG_PATH=ROOT/"configs"/"Technical_Development_Configuration.json"
CONFIG_HASH=hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()

def _append_csv(path,row):
    p=Path(path);d=pd.DataFrame([row])
    if p.exists():
        old=pd.read_csv(p)
        d=pd.concat([old,d],ignore_index=True,sort=False)
    d.to_csv(p,index=False)

def _load_static(device):
    key=str(device)
    if key in _static:return _static[key]
    inv=pd.read_csv(base.GRAPH/"Heterogeneous_Graph_Node_Inventory.csv")
    clusters=inv[inv.node_type.eq("ev_cluster")].sort_values("node_index").reset_index(drop=True)
    transformers=inv[inv.node_type.eq("transformer")].sort_values("node_index").reset_index(drop=True)
    fleet=pd.read_csv(base.FLEETDIR/"EV_Fleet_20000.csv",low_memory=False)
    clmap=pd.read_csv(base.FLEETDIR/"EV_Cluster_Inventory_200.csv").set_index("EV_cluster_id")
    stationmap=pd.read_csv(base.FLEETDIR/"Station_Bus_Transformer_Mapping.csv").set_index("station_id")
    capmap=pd.read_csv(ROOT/"18_Connected_Electrical_Network"/"Selected_Network_Transformers.csv").set_index("id")
    net=base.pp.from_json(str(ROOT/"18A_Power_Flow_and_Fleet_Capacity_Validation"/"Native_Pandapower_Network.json"))
    ppc=base.to_ppc(net,init="flat");lookup=net._pd2ppc_lookups["bus"]
    pf=base.SparseNativePowerFlow(ppc,net,lookup,device=key)
    cids=clusters.node_id.astype(str).tolist();tids=transformers.node_id.astype(str).tolist()
    tranlocal={t:i for i,t in enumerate(tids)}
    cluster_transformer=[str(clmap.loc[c,"transformer_id"]) for c in cids]
    c_ti=np.array([tranlocal[t] for t in cluster_transformer],dtype=np.int64)
    busnames={str(n):int(i) for i,n in zip(net.bus.index,net.bus.name)}
    station_bus=[]
    for c in cids:
        sid=str(clmap.loc[c,"station_id"]); native=str(stationmap.loc[sid,"native_bus_id"])
        station_bus.append(int(lookup[busnames[native]]))
    station_bus=torch.tensor(station_bus,dtype=torch.long,device=device)
    trnet=net.trafo[net.trafo.in_service.astype(bool)].copy();tr_l={str(n):i for i,n in enumerate(trnet.name.astype(str))}
    ntix=np.array([tr_l[t] for t in cluster_transformer],dtype=np.int64)
    nrating=torch.tensor(trnet.sn_mva.to_numpy()*1000.,dtype=torch.float64,device=device)
    node_order={t:f.sort_values("node_index").node_id.astype(str).tolist() for t,f in inv.groupby("node_type")}
    cfg=base.jread(ROOT/"configs"/"Technical_Development_Configuration.json")
    objective_ckpt=base.OBJOUT/"Integrated_Objective_One_Step_Checkpoint.pt"
    init_data=torch.load(objective_ckpt,map_location=device,weights_only=False)
    model0=base.MaskAwareTypedGraphCandidate(list(node_order),[])
    # State dict is loaded once the day's relation schema has been observed.
    val={"inv":inv,"clusters":clusters,"transformers":transformers,"fleet":fleet,"clmap":clmap,"stationmap":stationmap,
      "capmap":capmap,"net":net,"lookup":lookup,"pf":pf,"cids":cids,"tids":tids,"tranlocal":tranlocal,
      "cluster_transformer":cluster_transformer,"c_ti":c_ti,"busnames":busnames,"station_bus":station_bus,
      "trnet":trnet,"net_tr_loc":tr_l,"ntix":ntix,"nrating":nrating,"node_order":node_order,"cfg":cfg,
      "init_state":init_data["model_state_dict"]}
    _static[key]=val
    return val

def _derive_cluster_rows(context, static, fleet_index, interval_sessions, k):
    cids=static["cids"]; by={c:[] for c in cids}
    for r in interval_sessions.to_dict("records"):
        by[str(r["EV_cluster_id"])].append(r)
    allcap=fleet_index.groupby("EV_cluster_id").battery_capacity_kWh.sum().to_dict()
    time_utc=pd.Timestamp(context.date_utc,tz="UTC")+pd.Timedelta(minutes=15*k)
    rows=[]
    for cid in cids:
        rs=by[cid]; caps=[]; socs=[]; eligible=0; ch=dis=0.; remains=[]
        for r in rs:
            ev=str(r["synthetic_ev_id"]);f=fleet_index.loc[ev]; state=static["engine"].states[ev]
            cap=float(f.battery_capacity_kWh);ov=float(r["overlap_hours"]);caps.append(cap);socs.append(state.soc)
            ch+=float(f.max_charge_kW)*ov/.25
            if bool(f.V2G_eligible) and bool(r.get("bidirectional_port_compatible",False)):
                eligible+=1;dis+=float(f.max_discharge_kW)*ov/.25
            remains.append(max(0.,(pd.Timestamp(r["departure_utc"])-time_utc).total_seconds()/3600.))
        totalcap=sum(caps);weighted=(sum(a*b for a,b in zip(caps,socs))/totalcap) if totalcap else .5
        rows.append({"EV_cluster_id":cid,"connected_EV_count_pre_dispatch":len(rs),"available_eligible_EV_count_pre_dispatch":eligible,
          "connected_battery_capacity_kWh":totalcap,"all_member_battery_capacity_kWh":float(allcap.get(cid,0.)),
          "available_charge_power_interval_avg_kW":ch,"available_discharge_power_interval_avg_kW":dis,
          "minimum_remaining_connection_hours":min(remains) if remains else 0.,"capacity_weighted_SOC_pre_dispatch":weighted})
    return pd.DataFrame(rows)

def prepare_window(start,length,device,run_id,split="train",evaluation_checkpoint=None):
    date=base.DAY
    context=build_training_window_context(date,generate_reference=True,split=split)
    static=_load_static(device)
    win,dyn=context.graph_window,context.dynamic_edges
    evtraj=pd.concat([z.assign(interval_index=k) for k,z in enumerate(context.interval_sessions)],ignore_index=True)
    if len(evtraj):
        evtraj["synthetic_ev_id"]=evtraj.synthetic_ev_id.astype(str);evtraj["session_id"]=evtraj.session_id.astype(str);evtraj["EV_cluster_id"]=evtraj.EV_cluster_id.astype(str)
    fleet=static["fleet"];fleet["synthetic_ev_id"]=fleet.synthetic_ev_id.astype(str)
    fleet_index=fleet.set_index("synthetic_ev_id",drop=False)
    # Session availability includes port flags; V2G eligibility comes from the
    # registered fleet record and is never inferred from charging history.
    if len(evtraj):
        evtraj["V2G_eligible"]=evtraj.synthetic_ev_id.map(fleet_index.V2G_eligible).fillna(False).astype(bool)
    engine=base.EVStateEngine(fleet.to_dict("records"));static["engine"]=engine
    cst=pd.concat([_derive_cluster_rows(context,static,fleet_index,context.interval_sessions[k],k).assign(interval_index=k) for k in range(96)],ignore_index=True)
    evcluster=pd.read_csv(base.FLEETDIR/"EV_Cluster_Mapping.csv",usecols=["synthetic_ev_id","EV_cluster_id"]).rename(columns={"synthetic_ev_id":"ev_id"})
    evcluster["EV_cluster_id"]=evcluster.EV_cluster_id.astype(str)
    ref=context.reference_dispatch.copy()
    if len(ref):ref["ev_id"]=ref.ev_id.astype(str)
    target_ts=pd.date_range(pd.Timestamp(date,tz="UTC"),periods=96,freq="15min")
    lp=context.load_profiles.copy();rp=context.renewable_profiles.copy()
    lp["dt"]=target_ts;rp["dt"]=target_ts
    ac=pd.DataFrame({"interval_index":np.arange(96),"native_profile_timestamp":target_ts})
    profiles=context.transformer_profiles.copy()
    prof={(str(r.transformer_id),int(r.target_interval_index)):r for r in profiles.itertuples(index=False)}
    # Query flag helper uses this window's own immutable session cache; avoid
    # rescanning the 886 MB source session file for every interval.
    bidi_map=dict(zip(context.sessions.session_id.astype(str),context.sessions.bidirectional_port_compatible.astype(bool)))
    base.load_bidi_for_sessions=lambda ids, b=bidi_map:{str(i):bool(b.get(str(i),False)) for i in ids}
    model=None
    x0,p0,ei0,ea0=base.typed_inputs(win,base.GRAPH,0,dynamic=dyn)
    dyn_f=("ev_cluster","dynamic_connection_availability","charging_station");dyn_r=("charging_station","dynamic_connection_availability_reverse","ev_cluster")
    if dyn_f not in ei0:ei0[dyn_f]=torch.empty((2,0),dtype=torch.long);ea0[dyn_f]=torch.empty((0,10),dtype=torch.float32)
    if dyn_r not in ei0:ei0[dyn_r]=torch.empty((2,0),dtype=torch.long);ea0[dyn_r]=torch.empty((0,10),dtype=torch.float32)
    model=base.MaskAwareTypedGraphCandidate(list(x0),list(ei0)).to(device)
    model.load_state_dict(static["init_state"])
    ckpt_path=evaluation_checkpoint or _resume["checkpoint"]
    if ckpt_path and Path(ckpt_path).exists():
        ck=torch.load(ckpt_path,map_location=device,weights_only=False)
        if "model_state_dict" in ck:model.load_state_dict(ck["model_state_dict"])
    model.train(split=="train")
    cfg=static["cfg"];ow=cfg["model"]["objective_weight_proposal"]["full_proposed_vector"]
    pw={k:v for k,v in cfg["model"]["physics_loss_weights"].items() if k in {"SOC","power_balance","transformer","departure_SOC","EV_power","incentive_budget"}}
    prov=base.jread(base.OBJOUT/"Integrated_Objective_Normalization_Provenance.json")
    scales={k:float(prov[k]["scale"]) for k in ("grid_loss","generation_cost","transformer_overload","carbon","battery_degradation","EV_revenue","renewables","fairness","physics")}
    bcfg=cfg["battery"];coef=bcfg["coefficients"]
    objective=base.IntegratedPIGNNObjective(ow,pw,scales,daily_budget=2500.,replacement_cost=float(bcfg["battery_manufacturing_cost_proxy_USD_per_kWh"]),k1=float(coef["k1"]),dod_beta=float(coef["beta"]),k2=float(coef["k2_per_C"]),k3=float(coef["k3_fractional_SOH_per_hour"]),k4=float(coef["k4_per_C"]),temp_c=30.,tref_c=float(coef["T_ref_C"]),eta_charge=.908,eta_discharge=.90,dt_h=.25).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.00001)
    if _resume["optimizer"] is not None:opt.load_state_dict(_resume["optimizer"])
    # The remaining keys match the already verified recurrent loop interface.
    return {"win":win,"dyn":dyn,"inv":static["inv"],"clusters":static["clusters"],"transformers":static["transformers"],
      "cids":static["cids"],"tids":static["tids"],"evtraj":evtraj,"cst":cst,"fleet":fleet,"clmap":static["clmap"],
      "stationmap":static["stationmap"],"capmap":static["capmap"],"prof":prof,"ac":ac,"net":static["net"],"lookup":static["lookup"],
      "pf":static["pf"],"lp":lp,"rp":rp,"loads":pd.read_csv(ROOT/"18_Connected_Electrical_Network"/"Selected_Network_Loads.csv"),
      "gens":pd.read_csv(ROOT/"18_Connected_Electrical_Network"/"Selected_Network_Generators.csv"),"busnames":static["busnames"],
      "station_bus":static["station_bus"],"net_tr_loc":static["net_tr_loc"],"nrating":static["nrating"],"tranlocal":static["tranlocal"],
      "price":context.price.rename(columns={"ts":"ts"}),"ci":context.carbon.rename(columns={"ts":"ts"}),"ref":ref,"evcluster":evcluster,
      "engine":engine,"model":model,"objective":objective,"opt":opt,"context":context,"date":date,"fleet_index":fleet_index}

def run_window(date,device="cuda:0",length=96,start=0):
    if date not in permitted_training_dates():raise PermissionError(f"Not a usable training date: {date}")
    base.ENABLE_INTERVAL_RECOVERY=False
    memproc=base.psutil.Process();ram_before=base.psutil.virtual_memory().available/1024**3;rss_before=memproc.memory_info().rss/1024**3
    base.DAY=date;base.prepare=prepare_window
    result=base.run_slice(start,length,device,pilot=True)
    # The completed run_slice frame owns the large per-window context, pandas
    # frames, EV engine, sparse power-flow object and graph tensors. Its return
    # value is scalar-only; collect before loading the persisted checkpoint.
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize();torch.cuda.empty_cache()
    ram_after_compute=base.psutil.virtual_memory().available/1024**3;rss_after_compute=memproc.memory_info().rss/1024**3
    ck=torch.load(result["checkpoint"],map_location="cpu",weights_only=False)
    _resume["checkpoint"]=result["checkpoint"];_resume["optimizer"]=ck.get("optimizer_state_dict")
    latest=OUT/"Latest_Model_Checkpoint.pt"
    backup=OUT/"Latest_Model_Checkpoint_Pre_Generalized_Training.pt"
    if latest.exists() and not backup.exists():shutil.copy2(latest,backup)
    tmp=latest.with_suffix(".tmp");shutil.copy2(result["checkpoint"],tmp);tmp.replace(latest)
    hist_path=OUT/f"Objective_History_{result['run_id']}.csv"
    obj=pd.read_csv(hist_path) if hist_path.exists() else pd.DataFrame()
    h=pd.DataFrame();existing=pd.DataFrame()
    if len(obj):
        h= obj.copy();h.insert(0,"training_window_complete",length==96);h.insert(0,"partition","train");h.insert(0,"window_date",date);h.insert(0,"run_id",result["run_id"])
        history_path=OUT/"Training_Loss_History.csv"
        existing=pd.read_csv(history_path) if history_path.exists() else pd.DataFrame()
        pd.concat([existing,h],ignore_index=True,sort=False).to_csv(history_path,index=False)
    _append_csv(OUT/"Training_Window_Execution_Manifest.csv",{"window_id":f"UTC_{date}","date_utc":date,"partition":"train","start_interval":start,"interval_count":length,"complete_window":length==96,"gradient_norm":result["gradient_norm"],"parameter_update_l2_norm":result["parameter_update_l2_norm"],"runtime_seconds":result["runtime_seconds"],"peak_process_rss_gib":result["peak_process_rss_gib"],"gpu_peak_allocated_gib":result["gpu_peak_allocated_gib"],"checkpoint":str(latest),"status":result["status"]})
    completed=[]
    cp_path=OUT/"Generalized_Training_Checkpoint.pt"
    if cp_path.exists():
        try:completed=torch.load(cp_path,map_location="cpu",weights_only=False).get("completed_window_ids",[])
        except Exception:completed=[]
    if length==96 and f"UTC_{date}" not in completed:completed.append(f"UTC_{date}")
    training_ck={"model_state_dict":ck["model_state_dict"],"optimizer_state_dict":ck["optimizer_state_dict"],"epoch":1 if len(completed)==246 else 0,
      "current_epoch":1 if len(completed)==246 else 0,"completed_window_ids":completed,"last_window_id":f"UTC_{date}",
      "python_rng_state":random.getstate(),"numpy_rng_state":np.random.get_state(),"torch_rng_state":torch.get_rng_state(),
      "cuda_rng_states":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
      "training_loss_history":(pd.read_csv(OUT/"Training_Loss_History.csv").to_dict("records") if (OUT/"Training_Loss_History.csv").exists() else []),"configuration_sha256":CONFIG_HASH,"training_only":True}
    cp_tmp=cp_path.with_suffix(".tmp");torch.save(training_ck,cp_tmp);cp_tmp.replace(cp_path)
    status_path=OUT/"Training_Execution_Status.json"
    status={"status":"FULL_TRAINING_WINDOWS_IN_PROGRESS" if completed else "GENERALIZED_MULTIWINDOW_PILOT_COMPLETE_EPOCH_NOT_STARTED",
      "training_partition_usable_windows":246,"completed_full_training_windows":len(completed),"completed_window_ids":completed,
      "latest_run":result,"configuration_sha256":CONFIG_HASH,"validation_accessed":False,"frozen_test_accessed":False,
      "complete_epoch":len(completed)==246}
    status_path.write_text(json.dumps(status,indent=2,default=str),encoding="utf-8")
    # Drop pandas history copies and checkpoint object graphs before measuring
    # the worker's post-window footprint. Histories contain detached scalars.
    del ck,training_ck,obj,h,existing
    gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
    ram_after=base.psutil.virtual_memory().available/1024**3;rss_after=memproc.memory_info().rss/1024**3
    memory_path=OUT/"Window_Memory_Usage.csv"
    _append_csv(memory_path,{"window_id":f"UTC_{date}","worker_pid":os.getpid(),"ram_available_before_gib":ram_before,
      "process_rss_before_gib":rss_before,"ram_available_after_compute_gib":ram_after_compute,
      "process_rss_after_compute_gib":rss_after_compute,"ram_available_after_cleanup_gib":ram_after,
      "process_rss_after_cleanup_gib":rss_after,"gc_collected_objects":gc.collect(),
      "gpu_allocated_after_cleanup_gib":torch.cuda.memory_allocated()/1024**3 if torch.cuda.is_available() else 0.,
      "completed":True,"checkpoint_window_count":len(completed),"checkpoint_sha256":hashlib.sha256(cp_path.read_bytes()).hexdigest()})
    rp=OUT/f"Runtime_Profile_{result['run_id']}.csv"
    if rp.exists():
        prof=pd.read_csv(rp).iloc[0].to_dict()
        before=170.2125 if length==96 else np.nan
        rr={"date_utc":date,"interval_count":length,"before_full_day_runtime_seconds":before,"after_runtime_seconds":result["runtime_seconds"],
          "context_prepare_seconds":prof.get("context_reference_and_static_prepare_seconds"),"graph_loading_seconds":prof.get("graph_interval_loading_seconds"),
          "neural_forward_seconds":prof.get("neural_forward_seconds"),"electrical_fixedpoint_seconds":prof.get("electrical_fixedpoint_seconds"),
          "individual_state_update_seconds":prof.get("individual_state_update_seconds"),"projection_seconds":prof.get("projection_seconds"),
          "objective_seconds":prof.get("objective_seconds"),"backward_seconds":prof.get("backward_seconds"),"optimizer_update_seconds":prof.get("optimizer_update_seconds"),
          "checkpoint_serialization_seconds":prof.get("checkpoint_serialization_seconds"),"interval_journal_seconds":prof.get("interval_journal_seconds"),
          "peak_process_rss_gib":result["peak_process_rss_gib"],"peak_gpu_allocated_gib":result["gpu_peak_allocated_gib"],"comparison_note":"existing January 96-step baseline; different date inputs, not a controlled same-input performance comparison"}
        _append_csv(OUT/"Runtime_Profiling_Before_After.csv",rr)
    return result

def load_resume_state():
    state_path=OUT/"Generalized_Training_Checkpoint.pt"
    if state_path.exists():
        state=torch.load(state_path,map_location="cpu",weights_only=False)
        _resume["checkpoint"]=OUT/"Latest_Model_Checkpoint.pt"
        _resume["optimizer"]=state.get("optimizer_state_dict")
        try:
            random.setstate(state["python_rng_state"]);np.random.set_state(state["numpy_rng_state"]);torch.set_rng_state(state["torch_rng_state"])
            if torch.cuda.is_available() and state.get("cuda_rng_states") is not None:torch.cuda.set_rng_state_all(state["cuda_rng_states"])
        except Exception:pass
        return list(state.get("completed_window_ids",[]))
    latest=OUT/"Latest_Model_Checkpoint.pt"
    if latest.exists():
        ck=torch.load(latest,map_location="cpu",weights_only=False);_resume["checkpoint"]=latest;_resume["optimizer"]=ck.get("optimizer_state_dict")
    return []

def train_full_partition(device="cuda:0"):
    completed=load_resume_state();dates=permitted_training_dates()
    base.ENABLE_INTERVAL_RECOVERY=False
    for i,date in enumerate(dates,1):
        if f"UTC_{date}" in completed:continue
        try:
            print(f"FULL_PARTITION window={i}/246 date={date} available_ram_gib={base.need_ram(.25):.3f}",flush=True)
            result=run_window(date,device,96,0)
            completed.append(f"UTC_{date}")
            print(json.dumps({"window_number":i,"date":date,"status":result["status"],"loss":float(pd.read_csv(OUT/f"Objective_History_{result['run_id']}.csv").total_loss.mean()),"runtime_seconds":result["runtime_seconds"]}),flush=True)
        except Exception as exc:
            status={"status":"INTERRUPTED_RESUMABLE","completed_window_ids":completed,"next_window_id":f"UTC_{date}","error":repr(exc),"partition_windows":246,"validation_accessed":False,"frozen_test_accessed":False}
            (OUT/"Training_Execution_Status.json").write_text(json.dumps(status,indent=2),encoding="utf-8")
            raise
    final={"status":"FULL_TRAINING_EPOCH_COMPLETE_VALIDATION_PENDING","training_partition_usable_windows":246,"completed_full_training_windows":len(completed),"completed_window_ids":completed,"epoch":1,"validation_windows":44,"validation_evaluation":"PENDING_SEPARATE_EVALUATION_PATH","validation_accessed":False,"frozen_test_accessed":False,"configuration_sha256":CONFIG_HASH}
    (OUT/"Training_Execution_Status.json").write_text(json.dumps(final,indent=2),encoding="utf-8")
    return final

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--date");ap.add_argument("--length",type=int,default=96);ap.add_argument("--start",type=int,default=0);ap.add_argument("--device",default="cuda:0" if torch.cuda.is_available() else "cpu");ap.add_argument("--all-training",action="store_true")
    a=ap.parse_args();base.ENABLE_INTERVAL_RECOVERY=False
    if a.all_training:print(json.dumps(train_full_partition(a.device),default=str),flush=True)
    elif a.date:
        load_resume_state()
        print(json.dumps(run_window(a.date,a.device,a.length,a.start),default=str),flush=True)
    else:ap.error("Supply --date or --all-training")

if __name__=="__main__":main()
