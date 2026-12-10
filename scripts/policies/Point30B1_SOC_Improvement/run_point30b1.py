"""Point 30B.1 validation-only execution for deadline-aware allocation.

Uses only the existing 2025-09-22 validation window, saved PI-GNN session
requests, the frozen reconstructed B1 comparator implementation, and original
validation split session records. No model training or test-split access occurs.
"""
from __future__ import annotations
import os
import gc, hashlib, importlib.util, json, os, sys, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import psutil

ROOT=Path((os.environ.get("PIGNN_V2G_ROOT", Path(__file__).resolve().parents[3])))
OUT=ROOT/"36_Final_Table_Based_Model"/"02_Optimization"/"Point30B1_SOC_Improvement"
SESS=ROOT/"19_EV_Fleet_and_Charging_Infrastructure"/"_work_sessions"
SCHED=ROOT/"32_Model_Optimization"/"Multiwindow_Run"
DATE="2025-09-22"
TEST_INTERVALS=(pd.Timestamp(DATE,tz="UTC"),pd.Timestamp(DATE,tz="UTC")+pd.Timedelta(days=1))
OUT.mkdir(parents=True,exist_ok=True)

def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def append_status(path,obj):
    path.write_text(json.dumps(obj,indent=2,default=str),encoding="utf-8")

def load_runner():
    p=ROOT/"30_Final_Experiments"/"reconstructed_baseline_runner.py"
    spec=importlib.util.spec_from_file_location("p30b1_reconstructed_baselines",p)
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    return mod

def build_local_validation_cache(runner):
    start,end=TEST_INTERVALS
    source_cache=OUT/f"validation_source_metadata_{DATE}.csv.gz"
    if source_cache.exists():
        allrows=pd.read_csv(source_cache,low_memory=False)
        allrows["arrival_utc"]=pd.to_datetime(allrows.arrival_utc,utc=True)
        allrows["departure_utc"]=pd.to_datetime(allrows.departure_utc,utc=True)
        allrows["assigned"]=allrows.assigned.astype(str).str.lower().isin(["true","1"])
    else:
        parts=[]
        for day in ["2025-09-19","2025-09-20","2025-09-21","2025-09-22"]:
            p=SESS/f"{day}.csv.gz"
            d=pd.read_csv(p,low_memory=False)
            d=d[d.target_data_split.astype(str).str.lower().eq("validation")].copy()
            d["arrival_utc"]=pd.to_datetime(d.arrival_utc,utc=True)
            d["departure_utc"]=pd.to_datetime(d.departure_utc,utc=True)
            d=d[(d.arrival_utc<end)&(d.departure_utc>start)]
            parts.append(d)
            del d
        allrows=pd.concat(parts,ignore_index=True)
        allrows=allrows.sort_values(["session_id","arrival_utc"]).drop_duplicates("session_id",keep="last")
        allrows["assigned"]=allrows.assigned.astype(str).str.lower().isin(["true","1"])
        allrows.to_csv(source_cache,index=False,compression="gzip")
    departure_mask=(allrows.departure_utc>=start)&(allrows.departure_utc<end)
    dep=allrows.loc[departure_mask].copy()
    missing=dep.loc[~dep.assigned]
    assigned=allrows.loc[allrows.assigned].copy()
    # Keep only the fields used by the frozen Point 25.5 loading/policy logic.
    cols=["session_id","synthetic_ev_id","arrival_utc","departure_utc","requested_energy_known_to_model",
          "station_id","port_id","transformer_id","EV_cluster_id","bidirectional_port_compatible"]
    local_cache=OUT/f"validation_session_cache_{DATE}.csv.gz"
    assigned[cols].to_csv(local_cache,index=False,compression="gzip")
    unserved_path=OUT/f"validation_unserved_counts_{DATE}.csv"
    pd.DataFrame([{"date_utc":DATE,"unserved_arrival_count":int(len(missing)),
                   "population_definition":"unassigned source sessions with departure in evaluation UTC day; validation split only"}]).to_csv(unserved_path,index=False)
    runner.CACHE=OUT
    runner.UNSERVED=unserved_path
    runner.CACHE_FILE_OVERRIDE=local_cache
    # frozen loader's naming convention, limited to this local validation cache.
    cache_path=OUT/f"date={DATE}.csv.gz"
    if cache_path.exists():
        local_cache.unlink(missing_ok=True)
    else:
        local_cache.rename(cache_path)
    if not cache_path.exists():raise RuntimeError("local validation cache was not persisted")
    count={"source_rows_overlapping_day":int(len(allrows)),"assigned_overlapping_rows":int(len(assigned)),
           "departures_total":int(len(dep)),"assigned_departures":int(dep.assigned.sum()),
           "unserved_departures":int((~dep.assigned).sum()),"unique_departure_session_ids":int(dep.session_id.nunique()),
           "source_split_values":sorted(allrows.target_data_split.astype(str).unique().tolist()),
           "unserved_reasons":missing.unserved_reason.value_counts(dropna=False).to_dict()}
    if count["departures_total"]!=count["unique_departure_session_ids"]:raise ValueError("duplicate departure session IDs")
    if count["departures_total"]!=4617:raise ValueError(f"validation population differs from recorded matched population: {count['departures_total']}")
    return allrows,dep,count,cache_path

def load_model_requests():
    p=SCHED/"Session_Energy_Service_point27_five_window.csv"
    cols=["interval_index","session_id","charge_kw","discharge_kw","overlap_h","grid_charge_kwh","grid_export_kwh","realized_SOC_after"]
    d=pd.read_csv(p,usecols=cols,low_memory=False)
    d=d[d.interval_index.between(0,95)].copy()
    d.session_id=d.session_id.astype(str)
    if d.duplicated(["interval_index","session_id"]).any():raise ValueError("candidate request keys are not unique")
    return d

def model_schedule_paths():
    return {
      "Original frozen checkpoint":SCHED/"Session_Energy_Service_original_frozen.csv",
      "Point 27 five-window candidate":SCHED/"Session_Energy_Service_point27_five_window.csv"}

def audit_schedule(name,frame,sessions,headroom,departures_total,unserved,all_source=None):
    x=frame.copy()
    x.session_id=x.session_id.astype(str)
    meta=sessions[["session_id","synthetic_ev_id","arrival_utc","transformer_id","departure_utc","departure_SOC_target",
                   "max_charge_kW","max_discharge_kW","charge_efficiency","discharge_efficiency",
                   "battery_capacity_kWh","minimum_SOC","maximum_SOC","daily_grid_discharge_limit_kWh",
                   "V2G_eligible","bidirectional_port_compatible"]].drop_duplicates("session_id")
    x=x.merge(meta,on="session_id",how="left",validate="many_to_one",suffixes=("","_meta"))
    if x.transformer_id.isna().any():raise ValueError(f"{name}: missing transformer metadata")
    if x.duplicated(["interval_index","session_id"]).any():raise ValueError(f"{name}: duplicate session-interval keys")
    x["calc_charge_kwh"]=x.charge_kw*x.overlap_h
    x["calc_export_kwh"]=x.discharge_kw*x.overlap_h
    energy_res=max(float((x.calc_charge_kwh-x.grid_charge_kwh).abs().max()) if len(x) else 0.,
                   float((x.calc_export_kwh-x.grid_export_kwh).abs().max()) if len(x) else 0.)
    simultaneous=int(((x.charge_kw>1e-8)&(x.discharge_kw>1e-8)).sum())
    power=int(((x.charge_kw>x.max_charge_kW+1e-7)|(x.discharge_kw>x.max_discharge_kW+1e-7)).sum())
    soc=int(((x.realized_SOC_after<x.minimum_SOC-1e-8)|(x.realized_SOC_after>x.maximum_SOC+1e-8)).sum())
    v2g_mask=int(((x.discharge_kw>1e-8)&(~x.V2G_eligible.astype(bool)|~x.bidirectional_port_compatible.astype(bool))).sum())
    # Independent exact-overlap and SOC recurrence checks from saved powers.
    starts=TEST_INTERVALS[0]+pd.to_timedelta(x.interval_index.astype(int)*15,unit="min")
    ends=starts+pd.Timedelta(minutes=15)
    exact=(np.minimum(x.departure_utc.astype("int64").to_numpy(),ends.astype("int64").to_numpy())-
           np.maximum(x.arrival_utc.astype("int64").to_numpy(),starts.astype("int64").to_numpy())).clip(min=0)/3.6e12
    port_overlap_excess=int((x.overlap_h.to_numpy(float)>exact+1e-8).sum())
    x["independent_soc_delta"]=(x.grid_charge_kwh*x.charge_efficiency-x.grid_export_kwh/x.discharge_efficiency)/x.battery_capacity_kWh
    state=x.groupby(["synthetic_ev_id","interval_index"],as_index=False).independent_soc_delta.sum().sort_values(["synthetic_ev_id","interval_index"])
    state["expected_soc_after"]=state.groupby("synthetic_ev_id").independent_soc_delta.cumsum()+.50
    x=x.merge(state[["synthetic_ev_id","interval_index","expected_soc_after"]],on=["synthetic_ev_id","interval_index"],how="left",validate="many_to_one")
    soc_residual=float((x.realized_SOC_after-x.expected_soc_after).abs().max()) if len(x) else 0.
    daily=x.groupby("synthetic_ev_id").calc_export_kwh.sum()
    limits=meta.drop_duplicates("synthetic_ev_id").set_index("synthetic_ev_id").daily_grid_discharge_limit_kWh
    daily_viol=int((daily>limits.reindex(daily.index).fillna(0)+1e-7).sum())
    # Fixed-Q import-headroom check; this is transformer screening, not AC feasibility.
    x["net_kw"]=x.charge_kw-x.discharge_kw
    flows=x.groupby(["interval_index","transformer_id"],as_index=False).net_kw.sum()
    flows["headroom_kw"]=[headroom.get((str(r.transformer_id),int(r.interval_index)),0.) for r in flows.itertuples()]
    flows["overload_kw"]=(flows.net_kw-flows.headroom_kw).clip(lower=0)
    tr_viol=int((flows.overload_kw>1e-5).sum())
    dep=x.sort_values(["interval_index","session_id"]).groupby("session_id",as_index=False).tail(1)
    dep=dep[(dep.departure_utc>=TEST_INTERVALS[0])&(dep.departure_utc<TEST_INTERVALS[1])]
    satisfied=int((dep.realized_SOC_after>=dep.departure_SOC_target-.01).sum())
    # Include unserved requests as unsatisfied; no observed SOC is assigned to them.
    unmet_assigned=float(((dep.departure_SOC_target-dep.realized_SOC_after).clip(lower=0)*dep.battery_capacity_kWh).sum())
    # Unserved sessions have no realized battery state. Configured initial SOC is an assumption.
    src=all_source if all_source is not None else sessions
    assigned_dep_population=src[(src.assigned)&(src.departure_utc>=TEST_INTERVALS[0])&(src.departure_utc<TEST_INTERVALS[1])]
    unserved_meta=src[(~src.assigned)&(src.departure_utc>=TEST_INTERVALS[0])&(src.departure_utc<TEST_INTERVALS[1])]
    target_col="departure_SOC_target" if "departure_SOC_target" in unserved_meta.columns else "departure_SOC_target_assumption"
    unmet_unserved=float(((unserved_meta[target_col]-.50).clip(lower=0)*unserved_meta.battery_capacity_kWh).sum())
    unmet=unmet_assigned+unmet_unserved
    return {"policy":name,"total_departures":departures_total,"assigned_departures_in_population":int(len(assigned_dep_population)),
      "assigned_departures_with_state":int(dep.session_id.nunique()),"satisfied_departures":satisfied,
      "unsatisfied_departures":departures_total-satisfied,"departure_SOC_satisfaction_pct":100*satisfied/max(departures_total,1),
      "assigned_departure_SOC_satisfaction_pct":100*satisfied/max(len(assigned_dep_population),1),
      "mean_departure_SOC_assigned_state_only":float(dep.realized_SOC_after.mean()) if len(dep) else np.nan,
      "unmet_target_battery_energy_kWh":unmet,"grid_side_charging_energy_kWh":float(x.grid_charge_kwh.sum()),
      "grid_side_discharging_energy_kWh":float(x.grid_export_kwh.sum()),"unserved_arrivals":unserved,
      "SOC_constraint_violation_records":soc,"power_limit_violation_records":power,
      "charge_discharge_exclusivity_violations":simultaneous,"V2G_eligibility_or_port_mask_violations":v2g_mask,
      "overlap_exceeds_exact_connection_records":port_overlap_excess,"SOC_recurrence_max_abs_residual":soc_residual,
      "daily_discharge_limit_violations":daily_viol,
      "fixed_Q_transformer_violation_intervals":tr_viol,"max_fixed_Q_transformer_overload_kW":float(flows.overload_kw.max()) if len(flows) else 0.,
      "max_energy_reconciliation_residual_kWh":energy_res,
      "unmet_energy_assumption":"unserved departure sessions use configured initial SOC 0.50; no realized SOC imputed",
      "generation_cost_objective_USD":"UNAVAILABLE for reconstructed dispatch; saved model objective is not recomputed here",
      "battery_degradation_objective_USD":"UNAVAILABLE for reconstructed dispatch; dispatch-level objective not independently recomputed",
      "execution_time_seconds":np.nan}

def main():
    start_run=time.perf_counter();proc=psutil.Process();mem0={"rss_gib":proc.memory_info().rss/2**30,"available_gib":psutil.virtual_memory().available/2**30}
    if mem0["available_gib"]<.20:raise MemoryError(f"available RAM guard: {mem0['available_gib']:.3f} GiB < 0.200 GiB")
    runner=load_runner()
    source,dep_source,pop,cache=build_local_validation_cache(runner)
    context_path=OUT/f"prepared_validation_context_{DATE}.pkl"
    if context_path.exists():
        import pickle
        with open(context_path,"rb") as f: s,head,base_loading,price,station,n_unserved=pickle.load(f)
    else:
        s,head,base_loading,price,station,n_unserved=runner.load_inputs(DATE)
        import pickle
        with open(context_path,"wb") as f:pickle.dump((s,head,base_loading,price,station,n_unserved),f,protocol=pickle.HIGHEST_PROTOCOL)
    if len(s)!=pop["assigned_overlapping_rows"]:raise ValueError(f"cache/loader count mismatch {len(s)} != {pop['assigned_overlapping_rows']}")
    requests=load_model_requests()
    all_out=[];all_dep=[];summaries=[]
    # Frozen reconstructed baseline, using saved dispatch from the prior attempt
    # when available; no completed policy execution is needlessly repeated.
    b_file=OUT/f"B1_Reconstructed_Baseline_Dispatch_{DATE}.csv.gz"
    bd_file=OUT/f"B1_Reconstructed_Baseline_Departures_{DATE}.csv"
    if b_file.exists() and bd_file.exists():
        bo=pd.read_csv(b_file,compression="gzip");bd=pd.read_csv(bd_file)
        bs={"runtime_seconds":np.nan,"runtime_note":"first B1 execution completed before a later allocator exception; exact loop runtime was not persisted"}
    else:
        t=time.perf_counter();bo,bd,bs=runner.run_method("B1_UNCONTROLLED",DATE,s,head,base_loading,price,station,n_unserved)
        bs["runtime_seconds"]=time.perf_counter()-t
        bo.to_csv(b_file,index=False,compression="gzip");bd.to_csv(bd_file,index=False)
    base_audit=audit_schedule("Reconstructed baseline (B1 uncontrolled)",bo.rename(columns={"charge_grid_kW":"charge_kw","discharge_grid_kW":"discharge_kw","charge_grid_kWh":"grid_charge_kwh","discharge_grid_kWh":"grid_export_kwh","overlap_hours":"overlap_h","soc_after":"realized_SOC_after","interval_index":"interval_index"}),s,head,4617,n_unserved,source)
    base_audit["execution_time_seconds"]=bs.get("runtime_seconds",np.nan)
    summaries.append(base_audit)

    # Run deadline-aware correction against the saved five-window candidate's
    # individual requests; this is post-inference allocation, not retraining.
    t=time.perf_counter();co,cd,ct,cs=__import__("deadline_aware_allocation").run_deadline_candidate(DATE,s,head,requests,n_unserved)
    cs["execution_time_seconds"]=time.perf_counter()-t
    co.to_csv(OUT/f"Deadline_Aware_Corrected_Dispatch_{DATE}.csv.gz",index=False,compression="gzip")
    cd.to_csv(OUT/f"Deadline_Aware_Corrected_Departures_{DATE}.csv",index=False)
    ct.to_csv(OUT/f"Deadline_Aware_Corrected_Transformer_Screen_{DATE}.csv",index=False)
    co_audit=co.rename(columns={"charge_grid_kW":"charge_kw","discharge_grid_kW":"discharge_kw","soc_after":"realized_SOC_after",
        "charge_grid_kWh":"grid_charge_kwh","discharge_grid_kWh":"grid_export_kwh",
        "overlap_hours":"overlap_h"})
    summaries.append(audit_schedule("New deadline-aware allocation correction",co_audit,s,head,4617,n_unserved,source)|{"execution_time_seconds":cs["execution_time_seconds"]})
    all_out.append((bo,bd,bs));all_out.append((co,cd,cs))

    # Audit original and Point 27 candidate saved outputs without rerunning models.
    pre=OUT/f"Point30B1_Preexisting_Session_Performance_{DATE}.csv"
    known=pd.read_csv(ROOT/"32_Model_Optimization"/"Multiwindow_Run"/"Point27_Multiwindow_Service_Validation_Comparison.csv")
    known=known[known.validation_date.astype(str).eq(DATE)]
    for label,p in model_schedule_paths().items():
        d=pd.read_csv(p,low_memory=False)
        # Map to normalized audit schema, retain realized powers and state.
        x=d.rename(columns={"charge_kw":"charge_kw","discharge_kw":"discharge_kw","grid_charge_kwh":"grid_charge_kwh","grid_export_kwh":"grid_export_kwh","overlap_h":"overlap_h","realized_SOC_after":"realized_SOC_after"})
        aud=audit_schedule(label,x,s,head,4617,n_unserved,source)
        old_name="original_frozen" if label.startswith("Original") else "point27_five_window"
        prior=known.loc[known.checkpoint.eq(old_name)]
        if len(prior):
            for col,src in [("grid_side_charging_energy_kWh","grid_charging_kWh_exact_overlap"),("grid_side_discharging_energy_kWh","grid_export_kWh_exact_overlap")]:
                aud[col]=float(prior.iloc[0][src])
            aud["satisfied_departures"]=int(prior.iloc[0].satisfied_departures_logged)
            aud["unsatisfied_departures"]=4617-aud["satisfied_departures"]
            aud["departure_SOC_satisfaction_pct"]=float(prior.iloc[0].departure_satisfaction_pct_all)
            aud["unserved_arrivals"]=int(prior.iloc[0].departures_without_state)
        # Runtime is the saved evaluation component sum; context construction shown separately in note.
        runtimes=list((SCHED/"Validation").rglob("Runtime_Profile_20250922_i0_n96_*.csv"))
        chosen=None
        wanted="after_5" if old_name=="point27_five_window" else None
        if wanted:
            rps=list((SCHED/"Validation"/wanted).glob("Runtime_Profile_20250922_i0_n96_*.csv"))
        else:rps=list((ROOT/"32_Model_Optimization"/"Validation_Checkpoint_Comparison"/"original_frozen").glob("Runtime_Profile_20250922_i0_n96_*.csv"))
        if rps:
            rt=pd.read_csv(rps[-1]);second_cols=[c for c in rt.columns if c.endswith("_seconds")]
            aud["execution_time_seconds"]=float(rt.loc[0,second_cols].sum()) if len(rt) and second_cols else np.nan
        aud["saved_runtime_scope"]="saved evaluator profile; includes listed components and may include context-preparation; not directly comparable to policy loop wall time"
        summaries.append(aud)
        del d,x
    result=pd.DataFrame(summaries)
    # Requested objective terms: stored PI objective values remain available only for trained checkpoints.
    oc=pd.read_csv(ROOT/"32_Model_Optimization"/"Point27_Matched_Validation_Objective_Components.csv")
    for idx,row in result.iterrows():
        checkpoint="original_frozen" if row.policy.startswith("Original") else ("point27_five_window" if row.policy.startswith("Point 27") else None)
        if checkpoint:
            g=oc[(oc.checkpoint==checkpoint)&(oc.evaluation_date.astype(str)==DATE)]
            for component,key in [("generation_cost","generation_cost_objective_USD"),("battery_degradation","battery_degradation_objective_USD")]:
                vals=g.loc[g.component.eq(component),"mean_raw_component"]
                if len(vals):result.loc[idx,key]=float(vals.iloc[0])*96
    result["objective_scope_note"]="saved model objective components multiplied by 96 for trained checkpoints; B1 and corrected allocator objective not recomputed; incomparable/UNAVAILABLE where marked"
    result.to_csv(OUT/"Point30B1_Final_Performance_Comparison.csv",index=False)
    result.to_csv(OUT/"Point30B1_Before_After_Numerical_Table.csv",index=False)
    (OUT/"Validation_Population_Verification.json").write_text(json.dumps(pop,indent=2,default=str),encoding="utf-8")
    (OUT/"Execution_Status.json").write_text(json.dumps({"status":"COMPLETED_VALIDATION_WINDOW","validation_date":DATE,"split":"validation","test_partition_accessed":False,"population":pop,"memory_start":mem0,"memory_end":{"rss_gib":proc.memory_info().rss/2**30,"available_gib":psutil.virtual_memory().available/2**30},"total_runtime_seconds":time.perf_counter()-start_run,"candidate_type":"inference-time deadline-aware transformer-coupled allocation correction; no training or weight change","outputs":[str(p) for p in sorted(OUT.iterdir()) if p.is_file()]},indent=2,default=str),encoding="utf-8")
    print(result[["policy","total_departures","satisfied_departures","unsatisfied_departures","departure_SOC_satisfaction_pct","mean_departure_SOC_assigned_state_only","unmet_target_battery_energy_kWh","grid_side_charging_energy_kWh","grid_side_discharging_energy_kWh","unserved_arrivals","SOC_constraint_violation_records","fixed_Q_transformer_violation_intervals","generation_cost_objective_USD","battery_degradation_objective_USD","execution_time_seconds"]].to_string(index=False))
    print("POPULATION",json.dumps(pop,default=str))
    print("MEMORY_START",json.dumps(mem0))
    print("MEMORY_END",json.dumps({"rss_gib":proc.memory_info().rss/2**30,"available_gib":psutil.virtual_memory().available/2**30}))

if __name__=="__main__":
    try:main()
    except Exception:
        (OUT/"Execution_Traceback.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise
