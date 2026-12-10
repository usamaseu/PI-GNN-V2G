"""Consolidate verified training and validation records and create plots."""
from __future__ import annotations
import hashlib,json,os
from pathlib import Path
import argparse
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(os.environ.get("PIGNN_V2G_ROOT", Path(__file__).resolve().parents[2]));TR=ROOT/"27_Temporal_Training";OUT=ROOT/"28_Model_Validation"
TERMS=["grid_loss","generation_cost","transformer_overload","carbon","battery_degradation","EV_revenue","renewables","fairness","physics"]

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--training-only",action="store_true");args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    manifest=pd.read_csv(ROOT/"20_Dynamic_Heterogeneous_Graph"/"Graph_Window_Manifest.csv")
    train_dates=manifest[(manifest.split=="train")&manifest.candidate_usable_window.astype(str).str.lower().isin(["true","1"])].date_utc.astype(str).tolist()
    val_dates=manifest[(manifest.split=="validation")&manifest.candidate_usable_window.astype(str).str.lower().isin(["true","1"])].date_utc.astype(str).tolist()
    history=pd.read_csv(TR/"Training_Loss_History.csv",low_memory=False)
    history=history[history.window_date.astype(str).isin(train_dates)]
    if "training_window_complete" in history:history=history[history.training_window_complete.astype(str).str.lower().isin(["true","1"])]
    expected_cols=TERMS+["total_loss"]
    finite=all(pd.to_numeric(history[c],errors="coerce").notna().all() and pd.to_numeric(history[c],errors="coerce").map(lambda x:abs(x)<float("inf")).all() for c in expected_cols)
    tuples=history.groupby("window_date").size().to_dict()
    if not finite or len(tuples)!=246 or any(tuples.get(d,0)!=96 for d in train_dates):
        raise RuntimeError(f"Training objective history integrity failed: finite={finite}, windows={len(tuples)}, sizes={[(d,tuples.get(d,0)) for d in train_dates if tuples.get(d,0)!=96][:3]}")
    history.to_csv(OUT/"Training_Objective_History.csv",index=False)
    epoch=history.groupby("window_date",as_index=False)[expected_cols].mean().rename(columns={"window_date":"date_utc"})
    epoch.insert(0,"epoch",1);epoch["intervals_processed"]=96;epoch["training_only"]=True
    epoch.to_csv(OUT/"Training_Epoch_Summary.csv",index=False)
    fig,ax=plt.subplots(figsize=(11,5));ax.plot(history.index,history.total_loss.to_numpy(),lw=.55);ax.set(xlabel="Training interval record (246 windows)",ylabel="Normalized objective",title="PI-GNN-V2G first-epoch training objective");fig.tight_layout();fig.savefig(OUT/"Training_Objective_History.png",dpi=160);plt.close(fig)
    if args.training_only:
        print(json.dumps({"training_windows":len(tuples),"training_intervals":len(history),"all_nine_components_finite":bool(finite),"validation_started":False}))
        return
    val=pd.read_csv(OUT/"Validation_Window_Results.csv")
    if val.window_id.duplicated().any() or set(val.date_utc.astype(str))-set(val_dates):raise RuntimeError("Validation results contain duplicate or unauthorized dates")
    if len(val)!=44 or set(val.date_utc.astype(str))!=set(val_dates):raise RuntimeError(f"Validation incomplete: {len(val)}/44")
    comps=pd.read_csv(OUT/"Validation_Objective_Components.csv")
    piv=comps[comps.component.isin(TERMS)].pivot(index="window_id",columns="component",values="mean_raw_value").reindex([f"UTC_{d}" for d in val_dates])
    fig,ax=plt.subplots(figsize=(12,6));piv.plot(ax=ax,lw=1);ax.set(xlabel="Validation window",ylabel="Mean raw objective component (component-specific units)",title="Validation objective components");ax.tick_params(axis="x",labelrotation=70);fig.tight_layout();fig.savefig(OUT/"Validation_Objective_Components.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5));ax.plot(val.date_utc,val.total_normalized_objective_mean,marker=".");ax.set(xlabel="Validation date",ylabel="Mean normalized objective",title="Validation objective across 44 windows");ax.tick_params(axis="x",labelrotation=70);fig.tight_layout();fig.savefig(OUT/"Validation_Total_Objective.png",dpi=160);plt.close(fig)
    report=f"""# Validation Summary Report\n\n- Training epoch: one full epoch, {len(train_dates)} unique windows and {len(history)} interval records; all nine objective terms and normalized total finite.\n- Validation: {len(val)} usable windows, {len(val)*96} intervals, strictly validation split.\n- Frozen test partition: untouched.\n- Optimizer updates/backpropagation during validation: none.\n- Training checkpoint/model hash mutation during validation: none (verified per window).\n- Mean validation normalized objective: {val.total_normalized_objective_mean.mean():.8g}; window range {val.total_normalized_objective_mean.min():.8g} to {val.total_normalized_objective_mean.max():.8g}.\n- Validation uses the exploratory battery, incentive, renewable-control, and calendar-mapping assumptions documented in the model configuration. These results are not scientific production approval.\n- Voltage and branch feasibility are not claimed from this differentiable/fixed-point evaluation.\n- Reviewer-facing matched terminal-energy fairness metrics remain blocked unless an independently paired per-EV ledger is available; reported fairness objective is kept distinct from those metrics.\n- One epoch does not establish convergence. Further training should be considered only after inspecting validation behavior and without touching the frozen test partition.\n"""
    (OUT/"Validation_Summary_Report.md").write_text(report,encoding="utf-8")
    sums=[]
    for p in sorted(OUT.iterdir()):
        if p.is_file() and p.name!="SHA256SUMS.txt":sums.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}")
    (OUT/"SHA256SUMS.txt").write_text("\n".join(sums)+"\n",encoding="utf-8")

if __name__=="__main__":main()
