"""One-window, no-update evaluation on the frozen validation partition only."""
from __future__ import annotations
import os
import argparse, hashlib, json, os, sys, time, gc
from pathlib import Path
import pandas as pd
import torch

ROOT=Path((os.environ.get("PIGNN_V2G_ROOT", Path(__file__).resolve().parents[2])))
TRAIN=ROOT/"27_Temporal_Training"
OUT=ROOT/"28_Model_Validation"
PY=Path(sys.executable)
TRAIN_CODE=Path(__file__).resolve().parents[1]/"training"
sys.path.insert(0,str(TRAIN_CODE))
import train_temporal_pignn as base
import train_generalized_temporal_pignn as generalized
from training_window_context_builder import build_training_window_context

STATUS=OUT/"Validation_Execution_Status.json"
MODEL_CKPT=ROOT/"models"/"Frozen_PI_GNN_V2G_Checkpoint.pt"

def sha(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(4*1024*1024),b""):h.update(b)
    return h.hexdigest()

def state_hash(model)->str:
    h=hashlib.sha256()
    for k,v in sorted(model.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def append_row(path:Path,row):
    path.parent.mkdir(parents=True,exist_ok=True)
    frame=row.copy() if isinstance(row,pd.DataFrame) else pd.DataFrame([row])
    if path.exists():
        old=pd.read_csv(path)
        frame=pd.concat([old,frame],ignore_index=True,sort=False)
    keys=[k for k in ("window_id","component","interval_index") if k in frame.columns]
    if keys:frame=frame.drop_duplicates(subset=keys,keep="last")
    frame.to_csv(path,index=False)

def validation_dates():
    manifest=pd.read_csv(ROOT/"20_Dynamic_Heterogeneous_Graph"/"Graph_Window_Manifest.csv")
    q=manifest[(manifest.split=="validation") & manifest.candidate_usable_window.astype(str).str.lower().isin(["true","1"])]
    if q.date_utc.duplicated().any():raise RuntimeError("Validation manifest has duplicate usable dates")
    return q.sort_values("date_utc").date_utc.astype(str).tolist()

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--date",required=True);ap.add_argument("--device",default="cuda:0");a=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if Path(sys.executable).resolve()!=PY.resolve():raise RuntimeError(f"Wrong interpreter: {sys.executable}")
    allowed=validation_dates()
    if a.date not in allowed:raise PermissionError(f"Date is not one of the 44 usable validation windows: {a.date}")
    if not MODEL_CKPT.exists():raise FileNotFoundError(MODEL_CKPT)
    before_ckpt_hash=sha(MODEL_CKPT)
    state=torch.load(MODEL_CKPT,map_location="cpu",weights_only=False)
    ids=state.get("completed_window_ids",[])
    if len(ids)!=246 or len(set(ids))!=246 or state.get("last_window_id")!="UTC_2025-09-03":
        raise RuntimeError("Validation requires the verified completed 246-window training checkpoint")
    conf=ROOT/"configs"/"Technical_Development_Configuration.json"
    conf_hash=hashlib.sha256(conf.read_bytes()).hexdigest()
    if state.get("configuration_sha256")!=conf_hash:raise RuntimeError("Training checkpoint configuration hash mismatch")
    trained=state["model_state_dict"]
    del state;gc.collect()
    base.DAY=a.date;base.OUT=OUT;base.ENABLE_INTERVAL_RECOVERY=False
    base.need_ram(.25)
    captured={}
    def prepare(start,length,device,run_id):
        ctx=generalized.prepare_window(start,length,device,run_id,split="validation",evaluation_checkpoint=MODEL_CKPT)
        captured["model"]=ctx["model"]
        captured["model_hash_before"]=state_hash(ctx["model"])
        captured["context_summary"]={"date":a.date,"partition":"validation","sessions":int(len(ctx["context"].sessions)),
          "unserved_arrivals":int(getattr(ctx["context"],"unserved_arrival_count",0)),"reference_rows":int(len(ctx["ref"])),
          "reference_cache_hash":str(getattr(ctx["context"],"reference_hash","")),"graph_nodes":sum(v.num_nodes for _,v in ctx["win"].node_items()),
          "initial_state_assumption":"0.50 provisional EV SOC; not measured"}
        return ctx
    base.prepare=prepare
    t0=time.perf_counter()
    result=base.run_slice(0,96,a.device,pilot=False,evaluation=True)
    elapsed=time.perf_counter()-t0
    model_hash_after=state_hash(captured["model"])
    if captured["model_hash_before"]!=model_hash_after or sha(MODEL_CKPT)!=before_ckpt_hash:
        raise RuntimeError("Validation changed trained parameters or checkpoint bytes")
    if result["status"]!="PASS_TEMPORAL_EVALUATION" or result["intervals_completed"]!=96 or result["optimizer_updated"] or result["backward_executed"]:
        raise RuntimeError("No-update full 96-interval validation did not pass execution checks")
    run_id=result["run_id"]
    obj=pd.read_csv(OUT/f"Objective_History_{run_id}.csv")
    inter=pd.read_csv(OUT/f"Interval_Execution_{run_id}.csv")
    projected_path=OUT/f"Realized_Projected_State_{run_id}.csv"
    projected=pd.read_csv(projected_path) if projected_path.exists() else pd.DataFrame()
    objective_cols=["grid_loss","generation_cost","transformer_overload","carbon","battery_degradation","EV_revenue","renewables","fairness","physics"]
    if len(obj)!=96 or not set(objective_cols).issubset(obj.columns):raise RuntimeError("Validation objective history lacks 96 intervals or all nine terms")
    if not all(pd.to_numeric(obj[c],errors="coerce").map(lambda x:pd.notna(x) and abs(x)<float("inf")).all() for c in objective_cols+["total_loss"]):raise FloatingPointError("Nonfinite validation objective metric")
    row={"window_id":f"UTC_{a.date}","date_utc":a.date,"partition":"validation","intervals":96,"status":"PASS",
      "total_normalized_objective_mean":float(obj.total_loss.mean()),"total_normalized_objective_sum":float(obj.total_loss.sum()),
      "soc_residual_abs_max":float(obj.soc_residual.abs().max()),"departure_soc_residual_abs_max":float(obj.departure_residual.abs().max()),
      "ev_power_residual_abs_max":float(obj.ev_power_residual.abs().max()),"power_balance_residual_abs_max":float(obj.power_balance_residual.abs().max()),
      "transformer_overload_objective_mean":float(obj.transformer_overload.mean()),"network_fixedpoint_convergence_rate":float(inter.network_fixedpoint_converged.mean()),
      "connected_ev_interval_max":int(inter.connected_evs.max()),"projected_session_interval_rows":int(len(projected)),
      "raw_neural_outputs_saved_separately":bool("raw_charge_fraction_mean" in inter.columns),
      "optimizer_updated":False,"backward_executed":False,"model_parameters_unchanged":True,"training_checkpoint_unchanged":True,
      "runtime_seconds":elapsed,"peak_process_rss_gib":result["peak_process_rss_gib"],"gpu_peak_allocated_gib":result["gpu_peak_allocated_gib"],
      "training_configuration_sha256":conf_hash,"training_checkpoint_sha256":before_ckpt_hash,**captured.get("context_summary",{})}
    append_row(OUT/"Validation_Window_Results.csv",row)
    for name in objective_cols:
        append_row(OUT/"Validation_Objective_Components.csv",{"window_id":row["window_id"],"component":name,"mean_raw_value":float(obj[name].mean()),"sum_raw_value":float(obj[name].sum()),"unit":"as defined by existing objective component; see objective provenance","normalized_total_mean":float(obj.total_loss.mean()),"verification":"PASS"})
    append_row(OUT/"Validation_Physical_Constraints.csv",{"window_id":row["window_id"],"soc_residual_abs_max":row["soc_residual_abs_max"],"departure_soc_residual_abs_max":row["departure_soc_residual_abs_max"],"ev_power_residual_abs_max":row["ev_power_residual_abs_max"],"power_balance_residual_abs_max":row["power_balance_residual_abs_max"],"transformer_overload_objective_mean":row["transformer_overload_objective_mean"],"native_fixedpoint_convergence_rate":row["network_fixedpoint_convergence_rate"],"voltage_or_branch_feasibility":"NOT_CLAIMED"})
    append_row(OUT/"Validation_Economic_Results.csv",{"window_id":row["window_id"],"EV_revenue_objective_mean":float(obj.EV_revenue.mean()),"battery_degradation_objective_mean":float(obj.battery_degradation.mean()),"generation_cost_objective_mean":float(obj.generation_cost.mean()),"carbon_objective_mean":float(obj.carbon.mean()),"renewables_objective_mean":float(obj.renewables.mean()),"incentive_realized_USD":float(projected.realized_incentive_payment_usd.sum()) if "realized_incentive_payment_usd" in projected else None,"incentive_budget_utilization":(float(projected.realized_incentive_payment_usd.sum())/2500.) if "realized_incentive_payment_usd" in projected else None,"unit_boundary":"raw objective values retain existing implementation units; realized incentive is USD"})
    append_row(OUT/"Validation_Fairness_Results.csv",{"window_id":row["window_id"],"status":"PARTIAL_BLOCKED_MATCHED_TERMINAL_ENERGY_AUDIT","jain_index":None,"benefit_per_available_kwh":None,"benefit_per_participating_ev":None,"benefit_percentiles":None,"participation_rates":None,"unserved_requests":captured.get("context_summary",{}).get("unserved_arrivals"),"reason":"The recurrent execution emits objective fairness but does not persist the per-EV paired terminal-energy-adjusted benefit ledger needed for reviewer fairness metrics. No fairness values are fabricated."})
    append_row(OUT/"Validation_Objective_Components.csv",{"window_id":row["window_id"],"component":"total_normalized_objective","mean_raw_value":float(obj.total_loss.mean()),"sum_raw_value":float(obj.total_loss.sum()),"unit":"normalized objective","verification":"PASS"})
    append_row(OUT/"Validation_Execution_Intervals.csv",inter.assign(window_id=row["window_id"]))
    status_path=STATUS
    current={"status":"VALIDATION_WINDOW_COMPLETE","completed_validation_windows":[],"validation_windows_total":44,"validation_intervals_total":4224,"training_checkpoint_sha256":before_ckpt_hash,"configuration_sha256":conf_hash,"frozen_test_accessed":False}
    if status_path.exists():current=json.loads(status_path.read_text(encoding="utf-8"))
    done=list(current.get("completed_validation_windows",[]))
    if row["window_id"] not in done:done.append(row["window_id"])
    current.update(status="VALIDATION_IN_PROGRESS",completed_validation_windows=done,completed_validation_windows_count=len(done),
      last_completed_window=row["window_id"],next_window_id=None,frozen_test_accessed=False,validation_accessed=True,
      training_checkpoint_sha256=before_ckpt_hash,configuration_sha256=conf_hash,last_window_result=row)
    tmp=status_path.with_suffix(".json.tmp");tmp.write_text(json.dumps(current,indent=2,default=str),encoding="utf-8");os.replace(tmp,status_path)
    print(json.dumps(row,default=str),flush=True)

if __name__=="__main__":main()

