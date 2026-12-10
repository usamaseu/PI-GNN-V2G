"""One-day isolated, RAM-guarded supervisor for reconstructed test policies."""
from __future__ import annotations
import os
import json, os, subprocess, sys, time
from pathlib import Path
import pandas as pd
import psutil

ROOT=Path((os.environ.get("PIGNN_V2G_ROOT", Path(__file__).resolve().parents[2])));OUT=ROOT/"30_Final_Experiments"
PY=Path(sys.executable)
RUNNER=OUT/"reconstructed_baseline_runner.py"
MANIFEST=ROOT/"20_Dynamic_Heterogeneous_Graph"/"Graph_Window_Manifest.csv"
RES=OUT/"Reconstructed_Baseline_Results";LOG=OUT/"Reconstructed_Baseline_Logs"
STATUS=OUT/"Point25_5_Baseline_Execution_Status.json";LOCK=OUT/"Point25_5_Baseline_Supervisor.lock"
RAM_GUARD_GIB=2.30
METHODS=["B1_UNCONTROLLED","B2_G2V_TOU","B3_RULE_V2G","B4_E_P","B5_CONTRACT_V2G","A6_UNIFORM_DISPATCH"]

def atomic_json(path,obj):
    tmp=path.with_suffix(path.suffix+".tmp");tmp.write_text(json.dumps(obj,indent=2),encoding="utf-8");os.replace(tmp,path)

def process_exists(script):
    psutil.process_iter.cache_clear()
    for p in psutil.process_iter(["pid","name","cmdline"]):
        try:
            if p.info["pid"]==os.getpid():continue
            if not (p.info.get("name") or "").lower().startswith("python"):continue
            cmd=" ".join(p.info.get("cmdline") or [])
            if script.lower() in cmd.lower():return int(p.info["pid"])
        except (psutil.AccessDenied,psutil.NoSuchProcess):continue
    return None

def completed(day,h):
    for m in METHODS:
        p=RES/f"{m}_{day}_Summary.json"
        if not p.exists():return False
        try:z=json.loads(p.read_text(encoding="utf-8"))
        except Exception:return False
        if z.get("window_status")!="COMPLETE" or z.get("baseline_config_sha256")!=h:return False
        if not (RES/f"{m}_{day}_Dispatch.csv").exists() or not (RES/f"{m}_{day}_Departures.csv").exists():return False
    return True

def main():
    # A process-table scan is unreliable on this managed Windows host (stale
    # short-lived Python records were returned). The exclusive lock is the
    # authoritative duplicate-worker guard; every worker is launched and
    # awaited synchronously by this supervisor.
    try: fd=os.open(LOCK,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:raise RuntimeError("Supervisor lock exists; inspect its PID before resuming")
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    config=OUT/"Point25_5_Reconstructed_Baseline_Configuration.json"
    import hashlib
    h=hashlib.sha256(config.read_bytes()).hexdigest()
    dates=pd.read_csv(MANIFEST);dates=dates[(dates.split=="test")&dates.candidate_usable_window.astype(str).str.lower().isin(["true","1"])]
    dates=dates.sort_values("date_utc").date_utc.astype(str).tolist()
    if len(dates)!=53:raise RuntimeError(f"Expected 53 frozen windows; manifest yields {len(dates)}")
    LOG.mkdir(exist_ok=True);state={"status":"RUNNING","split":"test","dates_total":len(dates),"config_sha256":h,"ram_launch_threshold_GiB":RAM_GUARD_GIB,"completed_dates":[],"current_date":None,"frozen_model_loaded":False,"last_error":None}
    atomic_json(STATUS,state)
    try:
        for idx,day in enumerate(dates,1):
            if completed(day,h):
                state["completed_dates"].append(day);continue
            # Wait only a bounded number of times for recovery; never lower the
            # established 2.30 GiB launch gate.
            for attempt in range(20):
                avail=psutil.virtual_memory().available/(1024**3)
                state.update(current_date=day,available_ram_GiB=avail,attempt=attempt+1,completed_count=len(state["completed_dates"]))
                atomic_json(STATUS,state)
                if avail>=RAM_GUARD_GIB:break
                if attempt==19:
                    state.update(status="PAUSED_FOR_SYSTEM_RAM",last_error=f"available {avail:.3f} GiB below unchanged {RAM_GUARD_GIB:.2f} GiB gate")
                    atomic_json(STATUS,state);return
                time.sleep(30)
            log=LOG/f"{day}.log"
            with log.open("w",encoding="utf-8") as f:
                p=subprocess.run([str(PY),str(RUNNER),"--date",day],stdout=f,stderr=subprocess.STDOUT,check=False)
            if p.returncode:
                state.update(status="FAILED_RESUMABLE",last_error=f"worker exit {p.returncode} for {day}",current_date=day)
                atomic_json(STATUS,state);return
            if not completed(day,h):
                state.update(status="FAILED_RESUMABLE",last_error=f"incomplete or hash-mismatched outputs for {day}",current_date=day)
                atomic_json(STATUS,state);return
            state["completed_dates"].append(day);state.update(current_date=None,completed_count=len(state["completed_dates"]),worker_windows_completed=idx)
            atomic_json(STATUS,state)
        # Aggregate only complete, hash-verified per-window outputs.
        rows=[]
        for day in dates:
            for m in METHODS:
                rows.append(json.loads((RES/f"{m}_{day}_Summary.json").read_text(encoding="utf-8")))
        frame=pd.DataFrame(rows);frame.to_csv(OUT/"Point25_5_Baseline_Window_Results.csv",index=False)
        agg=frame.groupby("baseline").agg(windows=("date_utc","nunique"),intervals=("intervals","sum"),departures=("departures","sum"),departure_shortfalls_gt_0p01=("departure_shortfalls_gt_0p01","sum"),grid_charge_kWh=("grid_charge_kWh","sum"),grid_discharge_kWh=("grid_discharge_kWh","sum"),unserved_arrivals=("unserved_arrivals_fixed_admission","sum"),port_blocked_overlap_hours=("port_blocked_overlap_hours_due_to_assigned_port_conflicts","sum"),transformer_overload_intervals=("fixed_Q_transformer_overload_intervals","sum"),max_transformer_overload_kW=("max_fixed_Q_overload_kW","max"),runtime_seconds=("runtime_seconds","sum")).reset_index()
        agg["departure_satisfaction_rate"]=1-agg.departure_shortfalls_gt_0p01/agg.departures
        agg.to_csv(OUT/"Point25_5_Baseline_Aggregates.csv",index=False)
        state.update(status="COMPLETE_FOR_EXECUTABLE_RECONSTRUCTED_POLICIES",completed_count=len(dates),blocked_methods=["B6_MLP","B7_LSTM","B8_STANDARD_GNN"],blocking_reason="No comparator checkpoints or source-specified training labels/objectives; no test fitting is permitted.")
        atomic_json(STATUS,state)
    finally:
        try:LOCK.unlink()
        except FileNotFoundError:pass

if __name__=="__main__":main()
