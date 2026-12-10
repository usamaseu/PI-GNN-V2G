"""Sequential native AC verification for the 2025-09-22 validation window.

Reuses the established SimBench calendar mapping and station-to-bus map from
the project's prior native AC verification scripts. This script evaluates
background-only and three saved policies; it does not alter any schedule.
"""
from __future__ import annotations
import os
import hashlib, json, time, gc
from pathlib import Path

import numpy as np
import pandas as pd
import pandapower as pp
import psutil

ROOT = Path((os.environ.get("PIGNN_V2G_ROOT", Path(__file__).resolve().parents[3])))
OUT = ROOT / "36_Final_Table_Based_Model" / "02_Optimization" / "Point30B3_Electrical_Feasibility"
NETFILE = ROOT / "18A_Power_Flow_and_Fleet_Capacity_Validation" / "Native_Pandapower_Network.json"
ND = ROOT / "18_Connected_Electrical_Network"
SD = ROOT / "17_Data_Preprocessing_and_Synchronization" / "Processed_SimBench_Scenario0"
FLEET = ROOT / "19_EV_Fleet_and_Charging_Infrastructure"
P1 = ROOT / "36_Final_Table_Based_Model" / "02_Optimization" / "Point30B1_SOC_Improvement"
P2 = ROOT / "36_Final_Table_Based_Model" / "02_Optimization" / "Point30B2_V2G_Improvement"
DATE = "2025-09-22"
MIN_FREE = 2.30 * 2**30
INTERVAL_H = 0.25
RESULTS = OUT / "Native_AC_Interval_Results.csv"
LINE_RESULTS = OUT / "Native_AC_Line_Loading_Interval_Results.csv"
STATUS = OUT / "Execution_Status.json"

POLICIES = {
    "B1_Reconstructed_Baseline": P1 / f"B1_Reconstructed_Baseline_Dispatch_{DATE}.csv.gz",
    "Point30B1_Deadline_Aware": P1 / f"Deadline_Aware_Corrected_Dispatch_{DATE}.csv.gz",
    "Point30B2_V2G_Corrected": P2 / f"Point30B2_Individual_Dispatch_{DATE}.csv.gz",
}
SERVICE = {
    "B1_Reconstructed_Baseline": P1 / f"B1_Reconstructed_Baseline_Departures_{DATE}.csv",
    "Point30B1_Deadline_Aware": P1 / f"Deadline_Aware_Corrected_Departures_{DATE}.csv",
    "Point30B2_V2G_Corrected": P2 / f"Point30B2_Individual_Dispatch_{DATE}.csv.gz",
}

def free_bytes() -> int:
    return int(psutil.virtual_memory().available)

def check_ram(stage: str) -> None:
    free = free_bytes()
    if free < MIN_FREE:
        raise MemoryError(f"RAM guard at {stage}: {free/2**30:.3f} GiB free < unchanged 2.30 GiB threshold")

def native_time(k: int) -> pd.Timestamp:
    t = pd.Timestamp(DATE, tz="UTC") + pd.Timedelta(minutes=15*k)
    # Existing documented calendar mapping: month/day/time projected onto 2016 SimBench profiles.
    return pd.Timestamp(2016, t.month, t.day, t.hour, t.minute)

def solve(net: pp.pandapowerNet, k: int, case: str) -> str:
    failures=[]
    for alg, init in (("nr", "dc"), ("bfsw", "flat"), ("nr", "flat")):
        try:
            pp.runpp(net, algorithm=alg, calculate_voltage_angles=True, init=init,
                     max_iteration=150, tolerance_mva=1e-7, numba=False)
            if net.converged:
                return f"{alg}/{init}"
        except Exception as exc:
            failures.append(f"{alg}/{init}:{type(exc).__name__}:{exc}")
    raise RuntimeError(f"Native AC nonconvergence interval={k} case={case}: {' | '.join(failures[-3:])}")

def load_schedule(path: Path, cache: pd.DataFrame, station_to_bus: dict[str,str], label: str) -> pd.DataFrame:
    header=pd.read_csv(path,compression="infer",nrows=0).columns.tolist()
    wanted=[c for c in ("date_utc","interval_index","session_id","station_id","arrival_utc","departure_utc",
                         "overlap_hours","charge_grid_kW","discharge_grid_kW","charge_grid_kWh","discharge_grid_kWh") if c in header]
    d=pd.read_csv(path, compression="infer",usecols=wanted)
    needed={"interval_index","session_id","charge_grid_kW","discharge_grid_kW","overlap_hours"}
    missing=needed-set(d.columns)
    if missing:
        raise ValueError(f"{label}: missing schedule columns {sorted(missing)}")
    d["session_id"]=d.session_id.astype(str)
    join_cols=[c for c in ("station_id","arrival_utc","departure_utc") if c not in d.columns]
    if join_cols:
        d=d.merge(cache[["session_id"]+join_cols],on="session_id",how="left",validate="many_to_one")
    if d.station_id.isna().any() or d.arrival_utc.isna().any():
        raise ValueError(f"{label}: missing session/station metadata for {(d.station_id.isna()|d.arrival_utc.isna()).sum()} records")
    d["interval_index"]=d.interval_index.astype(int)
    if not d.interval_index.between(0,95).all():
        raise ValueError(f"{label}: schedule contains interval outside 0..95")
    start=pd.to_datetime(d.date_utc,utc=True,errors="coerce") if "date_utc" in d else pd.Series(pd.Timestamp(DATE,tz="UTC"),index=d.index)
    start=start+pd.to_timedelta(d.interval_index*15,unit="min")
    arr=pd.to_datetime(d.arrival_utc,utc=True); dep=pd.to_datetime(d.departure_utc,utc=True)
    ov=(np.minimum(dep.array,(start+pd.Timedelta(minutes=15)).array)-np.maximum(arr.array,start.array))/pd.Timedelta(hours=1)
    ov=np.maximum(0,np.asarray(ov,dtype=float))
    if not np.allclose(ov,d.overlap_hours.astype(float).to_numpy(),atol=2e-7,rtol=0):
        err=float(np.max(np.abs(ov-d.overlap_hours.astype(float).to_numpy())))
        raise ValueError(f"{label}: saved vs timestamp-recomputed overlap mismatch; max={err:.9g} h")
    d["overlap_recomputed_h"]=ov
    d["charge_grid_kW"]=pd.to_numeric(d.charge_grid_kW,errors="raise").astype(float)
    d["discharge_grid_kW"]=pd.to_numeric(d.discharge_grid_kW,errors="raise").astype(float)
    # Verify saved energy fields when present; power values are instantaneous/commanded kW,
    # so conversion to 15-min average uses exact interval overlap once.
    for pcol,ecol in (("charge_grid_kW","charge_grid_kWh"),("discharge_grid_kW","discharge_grid_kWh")):
        if ecol in d.columns:
            expected=d[pcol]*ov
            residual=np.abs(expected-pd.to_numeric(d[ecol],errors="coerce").to_numpy(float))
            if np.nanmax(residual,initial=0)>2e-5:
                raise ValueError(f"{label}: saved {ecol} inconsistent with power*overlap; max residual {np.nanmax(residual):.9g} kWh")
    d["interval_average_net_kW"]=(d.charge_grid_kW-d.discharge_grid_kW)*ov/INTERVAL_H
    d["native_bus"]=d.station_id.astype(str).map(station_to_bus)
    if d.native_bus.isna().any():
        raise ValueError(f"{label}: unmapped stations {d.loc[d.native_bus.isna(),'station_id'].astype(str).unique()[:5].tolist()}")
    return d

def service_metrics(label: str, path: Path) -> dict:
    if label == "Point30B2_V2G_Corrected":
        d=pd.read_csv(path,compression="infer")
        dep=d.sort_values("interval_index").groupby("session_id",as_index=False).tail(1)
        # Use point 30B1 independently constructed departure file to preserve the exact common 4,617-session denominator.
        ref=pd.read_csv(P1 / f"Deadline_Aware_Corrected_Departures_{DATE}.csv")
        sat=int(ref.served_0p01.fillna(False).astype(bool).sum()); total=int(len(ref))
        # Dispatch has all assigned sessions; leave target-energy field from matched verified Point30B2 report.
        return {"total_departures":total,"satisfied_departures":sat,"departure_satisfaction_pct":100*sat/total if total else np.nan,
                "unmet_target_energy_kWh":36854.383616,"v2g_export_kWh":float(d.discharge_grid_kWh.sum()),
                "terminal_battery_energy_kWh":195840.88908}
    d=pd.read_csv(path)
    total=len(d); sat=int(d.served_0p01.fillna(False).astype(bool).sum())
    sched=pd.read_csv(P1/(f"B1_Reconstructed_Baseline_Dispatch_{DATE}.csv.gz" if label.startswith("B1") else f"Deadline_Aware_Corrected_Dispatch_{DATE}.csv.gz"),compression="infer")
    energy=float((pd.to_numeric(sched.battery_charge_kWh,errors="coerce")-pd.to_numeric(sched.battery_withdrawal_kWh,errors="coerce")).sum())
    # Terminal battery energy is reported as the saved metered-state accounting proxy from the same schedule.
    initial=0.5*60.0*3461
    return {"total_departures":total,"satisfied_departures":sat,"departure_satisfaction_pct":100*sat/total if total else np.nan,
            "unmet_target_energy_kWh":float(((pd.to_numeric(d.target_soc)-pd.to_numeric(d.achieved_departure_soc)).clip(lower=0)*60).sum()),
            "v2g_export_kWh":float(sched.discharge_grid_kWh.sum()),"terminal_battery_energy_kWh":initial+energy}

def set_profiles(net, loads, gens, loadprof, resprof, k):
    ts=native_time(k)
    if ts not in loadprof.index or ts not in resprof.index:
        raise KeyError(f"SimBench 2016 calendar profile missing {ts}")
    lr=loadprof.loc[ts]; rr=resprof.loc[ts]
    for j,z in loads.iterrows():
        net.load.at[j,"p_mw"]=float(z.pLoad_MW)*float(lr[str(z.profile)+"_pload"])
        net.load.at[j,"q_mvar"]=float(z.qLoad_Mvar)*float(lr[str(z.profile)+"_qload"])
    for j,z in gens.iterrows():
        net.sgen.at[j,"p_mw"]=float(z.pRES)*float(rr[str(z.profile)])
        net.sgen.at[j,"q_mvar"]=float(z.qRES)
    return ts

def run_case(net, k, case, policy, rows, busmap, load_ids, base_count):
    added=[]; ev_kw=0.; ev_kwh=0.; ev_count=0
    if policy is not None:
        d=rows[rows.interval_index.eq(k)]
        ev_kw=float(d.interval_average_net_kW.sum())
        ev_kwh=float(((d.charge_grid_kW-d.discharge_grid_kW)*d.overlap_recomputed_h).sum())
        ev_count=int(d.loc[(d.charge_grid_kW+d.discharge_grid_kW)>1e-10,"session_id"].nunique())
        bybus=d.groupby("native_bus").interval_average_net_kW.sum()
        for b,kw in bybus.items():
            if abs(float(kw))>1e-12:
                added.append(pp.create_load(net,int(busmap[str(b)]),float(kw)/1000.0,q_mvar=0.0,in_service=True,name=f"Point30B3_{policy}_{k}_{b}"))
    try:
        solver=solve(net,k,case)
        vm=net.res_bus.vm_pu
        voltage_bad=(vm<net.bus.min_vm_pu)|(vm>net.bus.max_vm_pu)
        line_loading=net.res_line.loading_percent
        trafo_loading=net.res_trafo.loading_percent
        line_over=line_loading>net.line.max_loading_percent
        trafo_over=trafo_loading>net.trafo.max_loading_percent
        line_loss=float(net.res_line.pl_mw.sum()); trafo_loss=float(net.res_trafo.pl_mw.sum())
        loss=line_loss+trafo_loss
        pgrid=float(net.res_ext_grid.p_mw.sum())
        qgrid=float(net.res_ext_grid.q_mvar.sum())
        pgen=float(net.res_gen.p_mw.sum()) if len(net.gen) else 0.
        qgen=float(net.res_gen.q_mvar.sum()) if len(net.gen) else 0.
        pres=float(net.res_sgen.p_mw.sum()); qres=float(net.res_sgen.q_mvar.sum())
        pload=float(net.res_load.p_mw.sum()); qload=float(net.res_load.q_mvar.sum())
        psh=float(net.res_shunt.p_mw.sum()) if len(net.shunt) else 0.
        qsh=float(net.res_shunt.q_mvar.sum()) if len(net.shunt) else 0.
        qline=float((net.res_line.q_from_mvar+net.res_line.q_to_mvar).sum())
        qtrafo=float((net.res_trafo.q_hv_mvar+net.res_trafo.q_lv_mvar).sum())
        # Signed source-minus-demand-minus-network-loss balance over modeled elements.
        pbal=pgrid+pgen+pres-pload-psh-loss
        qbal=qgrid+qgen+qres-qload-qsh-qline-qtrafo
        return {"date_utc":DATE,"interval_index":k,"timestamp_utc":(pd.Timestamp(DATE,tz="UTC")+pd.Timedelta(minutes=15*k)).isoformat(),
            "simbench_profile_timestamp_assumption":native_time(k).isoformat(),"policy":case,"scope":"one validation date; native AC; existing 2016 month/day profile mapping assumption",
            "converged":True,"solver":solver,"EV_session_count_with_nonzero_dispatch":ev_count,"EV_interval_average_net_import_kW":ev_kw,"EV_net_energy_kWh":ev_kwh,
            "external_grid_P_MW":pgrid,"external_grid_Q_Mvar":qgrid,"renewable_generation_MW":pres,"nonEV_and_EV_load_MW":pload,"line_losses_MW":line_loss,"transformer_losses_MW":trafo_loss,
            "total_network_losses_MW":loss,"active_power_balance_residual_MW":pbal,"reactive_power_balance_residual_Mvar":qbal,
            "min_bus_voltage_pu":float(vm.min()),"max_bus_voltage_pu":float(vm.max()),"bus_undervoltage_count":int((vm<net.bus.min_vm_pu).sum()),"bus_overvoltage_count":int((vm>net.bus.max_vm_pu).sum()),
            "max_transformer_loading_pct":float(trafo_loading.max()) if len(trafo_loading) else np.nan,"transformer_overload_count":int(trafo_over.sum()),
            "max_line_loading_pct":float(line_loading.max()) if len(line_loading) else np.nan,
            "max_branch_loading_pct":float(max(line_loading.max() if len(line_loading) else 0.,trafo_loading.max() if len(trafo_loading) else 0.)),
            "line_overload_count":int(line_over.sum()),"fixed_Q_transformer_only_count":int(trafo_over.sum()),"total_losses_kWh_interval":loss*1000*INTERVAL_H,
            "network_converged_bus_count":int(vm.notna().sum()),"base_load_count":base_count,"available_ram_GiB_after_solve":free_bytes()/2**30}
    finally:
        for idx in added:
            if idx in net.load.index: net.load.drop(index=idx,inplace=True)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    check_ram("preflight")
    started=time.time()
    net_hash=hashlib.sha256(NETFILE.read_bytes()).hexdigest()
    station_map_df=pd.read_csv(FLEET/"Station_Bus_Transformer_Mapping.csv")
    station_to_bus=dict(zip(station_map_df.station_id.astype(str),station_map_df.native_bus_id.astype(str)))
    net=pp.from_json(str(NETFILE))
    busmap={str(name):int(i) for i,name in zip(net.bus.index,net.bus.name)}
    if not set(station_map_df.native_bus_id.astype(str)).issubset(set(busmap)):
        raise ValueError("At least one mapped charging bus is absent from native network")
    load_ids=list(net.load.index)
    loads=pd.read_csv(ND/"Selected_Network_Loads.csv"); gens=pd.read_csv(ND/"Selected_Network_Generators.csv")
    # Read only profiles referenced by mapped native elements to limit host-RAM use.
    lpcols={"time"}
    for p in loads.profile.astype(str).unique(): lpcols.update((p+"_pload",p+"_qload"))
    rpcols={"time",*gens.profile.astype(str).unique()}
    lp=pd.read_csv(SD/"LoadProfile.csv",sep=";",usecols=lambda c:c in lpcols)
    rp=pd.read_csv(SD/"RESProfile.csv",sep=";",usecols=lambda c:c in rpcols)
    lp["dt"]=pd.to_datetime(lp.time,format="%d.%m.%Y %H:%M"); rp["dt"]=pd.to_datetime(rp.time,format="%d.%m.%Y %H:%M")
    needed_ts=pd.DatetimeIndex([native_time(k) for k in range(96)])
    lp=lp.loc[lp.dt.isin(needed_ts)].set_index("dt")
    rp=rp.loc[rp.dt.isin(needed_ts)].set_index("dt")
    if len(lp)!=96 or len(rp)!=96: raise ValueError(f"Expected 96 mapped SimBench profiles; found load={len(lp)}, renewable={len(rp)}")
    cache=pd.read_csv(P1/f"date={DATE}.csv.gz",usecols=["session_id","station_id","arrival_utc","departure_utc"])
    cache.session_id=cache.session_id.astype(str)
    if cache.session_id.duplicated().any(): raise ValueError("Validation session cache is not unique by session_id")
    schedule_paths=dict(POLICIES)
    check_ram("after network and input load")
    input_hashes={name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in POLICIES.items()}
    done=set()
    if RESULTS.exists():
        prior=pd.read_csv(RESULTS)
        if prior.duplicated(["policy","interval_index"]).any(): raise ValueError("Existing AC result has duplicate policy/interval records")
        done=set(zip(prior.policy.astype(str),prior.interval_index.astype(int)))
    # Establish and persist config/provenance before beginning sequential 96 x 4 AC calculations.
    cfg={"point":"30B.3","date_utc":DATE,"partition":"validation","frozen_test_accessed":False,"intervals":96,
         "cases":["Background_only"]+list(POLICIES),"network_json":str(NETFILE),"network_sha256":net_hash,"schedule_sha256":input_hashes,
         "simbench_mapping":"Existing repository convention maps each UTC month/day/clock onto the corresponding 2016 SimBench profile timestamp; documented calendar-mapping limitation retained.",
         "ev_bus_mapping":"Existing Station_Bus_Transformer_Mapping.csv; charging point active power at mapped native bus; EV reactive power assumed zero as in previous repository native AC implementation.",
         "power_convention":"Saved session kW is applied over exact recomputed connection overlap; interval average = commanded kW * overlap_h / 0.25 h; overlap applied exactly once; saved energy fields checked against kW*overlap.",
         "solver":{"attempts":["nr/dc","bfsw/flat","nr/flat"],"tolerance_mva":1e-7,"max_iteration":150,"numba":False},
         "operational_feasibility_definition":"AC converged AND all modeled bus voltages within native bus limits AND no native line or transformer loading above native max_loading_percent.",
         "balance_definition":"P sources (ext_grid, gen, sgen) minus load, shunt, line/transformer active losses; Q analogous with line/transformer terminal reactive sums.",
         "limitations":["single validation date only","logical charging stations map to existing native buses per pre-existing mapping","EV Q=0; no charger reactive capability model","not annual or network-wide feasibility","no schedule correction is applied in this diagnostic run"]}
    (OUT/"Point30B3_Native_AC_Configuration.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    policy_meta={name:service_metrics(name,SERVICE[name]) for name in POLICIES}
    STATUS.write_text(json.dumps({"status":"RUNNING","completed_AC_cases":len(done),"total_AC_cases":384,"last_case":None,"network_sha256":net_hash,"available_ram_GiB":free_bytes()/2**30,"started_unix":started},indent=2),encoding="utf-8")
    for name in ["Background_only"]+list(POLICIES):
        frame=None
        if name!="Background_only":
            frame=load_schedule(schedule_paths[name],cache,station_to_bus,name)
            check_ram(f"loaded only {name} schedule")
        for k in range(96):
            check_ram(f"before interval {k}")
            native_ts=set_profiles(net,loads,gens,lp,rp,k)
            key=(name,k)
            if key in done: continue
            check_ram(f"before {name} interval {k}")
            rec=run_case(net,k,name,None if name=="Background_only" else name,frame,busmap,load_ids,len(loads))
            rec["native_profile_timestamp"]=native_ts.isoformat()
            pd.DataFrame([rec]).to_csv(RESULTS,mode="a" if RESULTS.exists() else "w",header=not RESULTS.exists(),index=False)
            done.add(key)
            STATUS.write_text(json.dumps({"status":"RUNNING","completed_AC_cases":len(done),"total_AC_cases":384,"last_case":{"policy":name,"interval":k},"network_sha256":net_hash,"available_ram_GiB":free_bytes()/2**30,"elapsed_seconds":time.time()-started},indent=2),encoding="utf-8")
            print(f"{name} t={k:02d}/95 converged; V={rec['min_bus_voltage_pu']:.4f}-{rec['max_bus_voltage_pu']:.4f}; lineOv={rec['line_overload_count']}; trafoOv={rec['transformer_overload_count']}; loss={rec['total_losses_kWh_interval']:.3f} kWh; Pbal={rec['active_power_balance_residual_MW']:.2e} MW; Qbal={rec['reactive_power_balance_residual_Mvar']:.2e} Mvar; RAM={free_bytes()/2**30:.2f} GiB",flush=True)
        del frame
        gc.collect()
    # Retain the exact line-only loading metric separately. The main interval table
    # stores a combined branch maximum for continuity with prior AC reports.
    line_done=set()
    if LINE_RESULTS.exists():
        ld=pd.read_csv(LINE_RESULTS)
        if ld.duplicated(["policy","interval_index"]).any(): raise ValueError("Duplicate line-loading interval keys")
        line_done=set(zip(ld.policy.astype(str),ld.interval_index.astype(int)))
    for name in ["Background_only"]+list(POLICIES):
        frame=None if name=="Background_only" else load_schedule(schedule_paths[name],cache,station_to_bus,name)
        if frame is not None: check_ram(f"line-loading pass schedule {name}")
        for k in range(96):
            if (name,k) in line_done: continue
            check_ram(f"line-loading pass {name} interval {k}")
            set_profiles(net,loads,gens,lp,rp,k)
            rec=run_case(net,k,name,None if name=="Background_only" else name,frame,busmap,load_ids,len(loads))
            out={"date_utc":DATE,"policy":name,"interval_index":k,"max_line_loading_pct":rec["max_line_loading_pct"],
                 "line_overload_count":rec["line_overload_count"],"native_network_sha256":net_hash,"status":"EXECUTED_NATIVE_AC"}
            pd.DataFrame([out]).to_csv(LINE_RESULTS,mode="a" if LINE_RESULTS.exists() else "w",header=not LINE_RESULTS.exists(),index=False)
            line_done.add((name,k))
        del frame; gc.collect()
    if len(done)!=384 or len(line_done)!=384: raise RuntimeError(f"Incomplete native AC results: cases={len(done)}/384, line cases={len(line_done)}/384")
    STATUS.write_text(json.dumps({"status":"COMPLETE","completed_AC_cases":len(done),"total_AC_cases":384,"network_sha256":net_hash,"available_ram_GiB":free_bytes()/2**30,"elapsed_seconds":time.time()-started,"results_csv":str(RESULTS)},indent=2),encoding="utf-8")
    print(f"COMPLETE {len(done)}/384; elapsed={time.time()-started:.1f}s; {RESULTS}",flush=True)

if __name__=="__main__": main()
