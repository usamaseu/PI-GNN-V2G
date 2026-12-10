"""Memory-conscious extraction of already-saved PI-GNN-V2G results only."""
from __future__ import annotations
import os
import hashlib,json,re,shutil
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path((os.environ.get("PIGNN_V2G_ROOT", Path(__file__).resolve().parents[2]))); OUT=ROOT/"33_Final_Result_Extraction"
EXP=ROOT/"30_Final_Experiments"; VAL=ROOT/"28_Model_Validation"; OPT=ROOT/"32_Model_Optimization"
TABLES=OUT/"Supported_Tables"; FIGS=OUT/"Supported_Figures"
TABLES.mkdir(parents=True,exist_ok=True);FIGS.mkdir(parents=True,exist_ok=True)
def copy(src,dst):
 p=Path(src)
 if p.exists():shutil.copy2(p,dst);return True
 return False

# Source table/figure inventory comes from the submitted extracted manuscript.
text=(ROOT/"Original_Paper_Raw_Datasets"/"09_Physical_Parameter_Acquisition"/"manuscript_extracted.txt").read_text(encoding="utf-8",errors="replace")
# Preserve exact caption lines where present; multiline captions are separately
# mapped below from extracted text and the corresponding source-artifact audit.
fig_caps={int(n):cap.strip() for n,cap in re.findall(r'(?i)(?:Figure|Fig\.?)[ .]*(\d+)\.\s*([^\n]+)',text)}
table_caps={int(n):cap.strip() for n,cap in re.findall(r'(?i)Table\s*(\d+)\.\s*([^\n]+)',text)}
coverage=[]
for i in range(1,18):
 cap=fig_caps.get(i,"")
 if i in (1,2): status="CONCEPTUAL_SOURCE_EXISTS"; evidence="Original submitted manuscript figure; no regenerated research result required."
 elif i in (3,4,5,6): status="PARTIALLY_SUPPORTED"; evidence="Frozen-test and validation dispatch/objective artifacts exist; manuscript-comparable full system claims require matched protocols and complete physical verification."
 elif i in (7,8,9,10): status="PARTIALLY_SUPPORTED_OR_BLOCKED"; evidence="Renewable, carbon, revenue and incentive objective primitives/results exist, but complete verified accounting/fairness and terminal-energy matching remain incomplete."
 elif i==11: status="PARTIAL_SCENARIOS"; evidence="Eight-scenario artifacts exist; scenario execution status is incomplete/heterogeneous."
 elif i==12: status="PARTIAL_ABLATIONS"; evidence="A1 is suspended incomplete; other ablation definitions/results are partial or inference-only."
 elif i==13: status="PARTIAL_SCALABILITY"; evidence="Graph and smoke-test resources exist; full manuscript scalability curve is not supported by training/smoke evidence."
 elif i==14: status="ONE_EPOCH_ONLY"; evidence="One 246-window training epoch and 44 validation windows; no convergence claim supported."
 elif i==15: status="UNSUPPORTED"; evidence="Forecast uncertainty experiment not available in verified result artifacts."
 elif i==16: status="UNSUPPORTED"; evidence="EV adoption sensitivity experiment not available in verified result artifacts."
 else: status="UNSUPPORTED"; evidence="Grid-upgrade investment sweep not available in verified result artifacts."
 coverage.append({"item":f"Figure {i}","manuscript_caption":cap,"availability_status":status,"existing_evidence":evidence})
for i in sorted(set([1,2])):
 coverage.append({"item":f"Table {i}","manuscript_caption":table_caps.get(i,""),"availability_status":"SOURCE_TABLE_ONLY" if i==1 else "SETTINGS_RECONSTRUCTABLE","existing_evidence":"Table 1 is literature/context comparison, not project output." if i==1 else "Point 21 technical configuration and environment records; reconstructed settings must be distinguished from recovered manuscript values."})
pd.DataFrame(coverage).to_csv(OUT/"Manuscript_Table_Figure_Coverage.csv",index=False)

# Reusable result tables, copied from verified existing outputs without edits.
sources={
 "Frozen_Test_Aggregate_Statistics.csv":EXP/"Final_Test_Aggregate_Statistics.csv",
 "Frozen_Test_Objective_Component_Statistics.csv":EXP/"Final_Test_Objective_Component_Window_Statistics.csv",
 "Frozen_Test_Operational_Results.csv":EXP/"Final_Test_Operational_And_Computational_Results.csv",
 "Frozen_Test_Constraint_Diagnostics.csv":EXP/"Final_Test_Constraint_Residual_Diagnostics.csv",
 "Frozen_Test_Native_AC_Summary.csv":EXP/"Frozen_Test_Native_AC_Summary.csv",
 "Frozen_Test_Native_AC_Snapshots.csv":EXP/"Frozen_Test_Native_AC_Snapshots.csv",
 "Validation_44_Window_Summary.csv":VAL/"Final_Validation_Summary.csv",
 "Matched_Validation_Checkpoint_Comparison.csv":OPT/"Point27_Final_Performance_Comparison.csv",
 "Matched_Validation_Objective_Component_Comparison.csv":OPT/"Point27_Matched_Validation_Objective_Comparison.csv",
 "Matched_Validation_Dispatch_Metrics.csv":OPT/"Point27_Matched_Validation_Saved_Dispatch_Metrics.csv",
 "Feasible_V2G_Individual_Upper_Bounds.csv":OPT/"Point27_Feasible_V2G_Individual_Upper_Bounds.csv",
 "Performance_Gap_Matrix.csv":OPT/"Point27_Performance_Gap_Matrix.csv",
 "Baseline_Status.csv":EXP/"Point25_5_Baseline_Execution_Status.json",
 "Baseline_Completed_Aggregates.csv":EXP/"Point25_5_Baseline_Completed_Aggregates.csv",
 "Scenario_Status.csv":EXP/"Point25_5_Operating_Scenario_Status.csv",
 "Ablation_Status.csv":EXP/"Point25_4_Ablation_Execution_Status.csv",
 "Ablation_Test_Status.csv":EXP/"Ablation_Test_Status.csv",
 "Manuscript_Comparison_Audit.csv":EXP/"Point25_3_Manuscript_Comparison_Audit.csv",
}
copy_results=[]
for name,src in sources.items():
 ok=copy(src,TABLES/name);copy_results.append({"file":name,"source":str(src),"copied":ok})

# Table 2 settings from the explicitly proposed configuration, marked as proposed.
cfgp=ROOT/"configs"/"Technical_Development_Configuration.json"
cfg=json.loads(cfgp.read_text(encoding="utf-8"))
pd.json_normalize(cfg,sep=".").T.rename(columns={0:"proposed_value"}).assign(provenance="Point 21 technical development configuration; not necessarily original recovered setting").to_csv(TABLES/"Table2_Proposed_Settings_Provenance.csv")

# Canonical validation objective summaries: choose the latest successful
# evaluation status per date, preserving the 44-window split only.
statuses=[]
for p in VAL.glob("Temporal_Training_Status_*.json"):
 try:
  x=json.loads(p.read_text(encoding="utf-8"))
  if x.get("partition")=="validation" and x.get("status")=="PASS_TEMPORAL_EVALUATION" and x.get("intervals_completed")==96: statuses.append((x.get("training_date"),p.stat().st_mtime,p,x))
 except Exception:pass
bydate={}
for rec in statuses:
 if rec[0] not in bydate or rec[1]>bydate[rec[0]][1]:bydate[rec[0]]=rec
window_rows=[]
for date,_,sp,s in sorted(bydate.values()):
 hp=VAL/f"Objective_History_{s['run_id']}.csv"
 if not hp.exists():continue
 d=pd.read_csv(hp)
 row={"date":date,"run_id":s["run_id"],"intervals":int(s["intervals_completed"])}
 for c in ["grid_loss","generation_cost","transformer_overload","carbon","battery_degradation","EV_revenue","renewables","fairness","physics","total_loss"]:
  if c in d:row[c+"_mean"]=float(d[c].mean())
 window_rows.append(row)
window=pd.DataFrame(window_rows)
window.to_csv(TABLES/"Validation_Window_Objective_Components.csv",index=False)

# Publication-ready plots only from verified saved data.
if len(window):
 cols=[c for c in window if c.endswith('_mean') and c not in ('total_loss_mean',)]
 fig,axs=plt.subplots(3,3,figsize=(14,9),constrained_layout=True)
 for ax,col in zip(axs.flat,cols):
  ax.plot(window.date,window[col],marker='.',linewidth=1);ax.set_title(col.replace('_mean',''));ax.tick_params(axis='x',rotation=60);ax.grid(alpha=.25)
 fig.suptitle('Saved validation-window objective components (44 windows; frozen weights)')
 fig.savefig(FIGS/"Validation_Objective_Components_44_Windows.png",dpi=180);plt.close(fig)
 # Explicitly plot observed test objective distributions, copied from verified result.
for name in ["Frozen_Test_Objective.png","Frozen_Test_Objective_Distribution.png","Frozen_Test_Residual_Diagnostics.png","Frozen_Test_Charging_Reference_Comparison.png"]:
 copy(EXP/name,FIGS/name)
for name in ["Point25_5_Final_Energy_Comparison.png","Point25_5_Partial_Baseline_Service.png","Point25_5_Partial_Baseline_Energy.png"]:
 copy(EXP/name,FIGS/name)

# Lightweight provenance inventory and reproducibility manifest.
inv=[]
for p in sorted([*TABLES.glob('*'),*FIGS.glob('*')]):
 if p.is_file():inv.append({"path":str(p.relative_to(OUT)),"bytes":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()})
pd.DataFrame(inv).to_csv(OUT/"Extracted_File_Inventory.csv",index=False)
(OUT/"Extraction_Status.json").write_text(json.dumps({"status":"EXTRACTION_COMPLETE","training_restarted":False,"validation_repeated":False,"test_partition_accessed_during_extraction":False,"validation_successful_dates":len(window),"validation_expected_dates":44,"coverage_items":len(coverage),"copied_results":copy_results,"unsupported_figures":[15,16,17],"caveat":"Existing test outputs are included as frozen previously generated results. This script did not read test-window raw records or recompute test performance."},indent=2)+"\n",encoding="utf-8")
print(json.dumps({"status":"EXTRACTION_COMPLETE","validation_objective_windows":len(window),"coverage_items":len(coverage),"tables":len(list(TABLES.glob('*.csv'))),"figures":len(list(FIGS.glob('*.png')))},indent=2))
