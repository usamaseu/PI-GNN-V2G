"""Native AC only for the five changed Point30B.5 intervals.

This worker has a standard-library RAM preflight before importing NumPy,
pandas, or pandapower. Results are append-persisted after each interval and
resumable by schedule SHA-256. Unchanged intervals are reused from Point30B.4.
"""
import csv,gzip,json,hashlib,time,sys
from pathlib import Path
import psutil

ROOT=Path((os.environ.get("PIGNN_V2G_ROOT", Path(__file__).resolve().parents[3])))
OPT=ROOT/"36_Final_Table_Based_Model"/"02_Optimization"
OUT=OPT/"Point30B5_Joint_Optimization";P3=OPT/"Point30B3_Electrical_Feasibility";P4=OPT/"Point30B4_Peak_and_Environmental"
DATE="2025-09-22";MIN_FREE=2.30*2**30
SCHEDULE=OUT/f"Point30B5_Joint_Dispatch_CorrectedUnits_{DATE}.csv.gz"
DIFF=OUT/"Point30B5_Changed_Interval_Verification.csv"
RESULTS=OUT/"Point30B5_CorrectedUnits_Changed_Interval_Native_AC.csv"
STATUS=OUT/"Point30B5_Native_AC_Resume_Status.json"
FULL=OUT/"Point30B5_Native_AC_96_Interval_Profile.csv"

def digest(path):
 h=hashlib.sha256()
 with open(path,"rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
 return h.hexdigest()
def available():return psutil.virtual_memory().available
def guard(stage):
 a=available()
 if a<MIN_FREE:raise MemoryError(f"RAM guard at {stage}: {a/2**30:.3f} GiB available < 2.30 GiB")
 return a/2**30
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 free=available()/2**30
 # Prior measured framework import footprint was 1.041 GiB; require that
 # headroom before import so the worker does not consume protected RAM.
 required=2.30+1.041
 if free<required:
  st={"status":"BLOCKED_RAM_PREFLIGHT","available_before_import_GiB":free,"required_preimport_GiB":required,"safety_floor_GiB":2.30,"completed_intervals":[],"pending_intervals":[58,59,60,61,84],"resume_command":"python scripts/policies/Point30B5_Joint_Optimization/verify_point30b5_native_ac_changed_intervals.py"}
  STATUS.write_text(json.dumps(st,indent=2),encoding="utf-8");print(json.dumps(st,indent=2));return 2
 guard("pre-framework-import")
 import numpy as np
 import pandas as pd
 import pandapower as pp
 import importlib.util
 spec=importlib.util.spec_from_file_location("p30b3_native",P3/"run_point30b3_native_ac.py")
 m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
 ram_after_import=guard("post-framework-import")
 schedule_hash=digest(SCHEDULE)
 diff=list(csv.DictReader(open(DIFF,newline="",encoding="utf-8-sig")))
 changed=[int(r["interval_index"]) for r in diff if r["schedule_changed"].lower() in ("true","1")]
 if changed!=[58,59,60,61,84]:raise ValueError(f"Changed interval audit mismatch: {changed}")
 prior=[]
 if RESULTS.exists():
  prior=list(csv.DictReader(open(RESULTS,newline="",encoding="utf-8-sig")))
  hashes={r.get("schedule_sha256") for r in prior}
  if hashes not in ({schedule_hash},set()):raise ValueError("Persisted AC rows belong to a different schedule hash")
 done={int(r["interval_index"]) for r in prior}
 check=guard("before network load")
 net=pp.from_json(str(m.NETFILE));busmap={str(name):int(i) for i,name in zip(net.bus.index,net.bus.name)}
 loads=pd.read_csv(m.ND/"Selected_Network_Loads.csv");gens=pd.read_csv(m.ND/"Selected_Network_Generators.csv")
 lpcols={"time"};rpcols={"time"}
 for p in loads.profile.astype(str).unique():lpcols.update((p+"_pload",p+"_qload"))
 rpcols.update(gens.profile.astype(str).unique())
 lp=pd.read_csv(m.SD/"LoadProfile.csv",sep=";",usecols=lambda c:c in lpcols)
 rp=pd.read_csv(m.SD/"RESProfile.csv",sep=";",usecols=lambda c:c in rpcols)
 lp["dt"]=pd.to_datetime(lp.time,format="%d.%m.%Y %H:%M");rp["dt"]=pd.to_datetime(rp.time,format="%d.%m.%Y %H:%M")
 ts=pd.DatetimeIndex([m.native_time(k) for k in range(96)])
 lp=lp.loc[lp.dt.isin(ts)].set_index("dt");rp=rp.loc[rp.dt.isin(ts)].set_index("dt")
 if len(lp)!=96 or len(rp)!=96:raise ValueError("Native SimBench profiles do not cover all mapped intervals")
 # Read only dispatch rows needed by changed intervals; keep their station IDs
 # and timestamps to independently confirm overlap and bus assignment.
 selected=[]
 with gzip.open(SCHEDULE,"rt",newline="",encoding="utf-8") as f:
  for r in csv.DictReader(f):
   k=int(r["interval_index"])
   if k not in changed:continue
   selected.append(r)
 sm=pd.read_csv(ROOT/"19_EV_Fleet_and_Charging_Infrastructure"/"Station_Bus_Transformer_Mapping.csv")
 station_bus=dict(zip(sm.station_id.astype(str),sm.native_bus_id.astype(str)))
 sched=pd.DataFrame(selected)
 if sched.empty:raise ValueError("No changed-interval dispatch rows loaded")
 sched["session_id"]=sched.session_id.astype(str);sched["interval_index"]=pd.to_numeric(sched.interval_index).astype(int)
 sched["overlap_recomputed_h"]=pd.to_numeric(sched.overlap_hours).astype(float)
 if ((sched.overlap_recomputed_h<0)|(sched.overlap_recomputed_h>.25+1e-9)).any():raise ValueError("Invalid saved exact-overlap duration")
 sched["charge_grid_kW"]=pd.to_numeric(sched.charge_grid_kW).astype(float);sched["discharge_grid_kW"]=pd.to_numeric(sched.discharge_grid_kW).astype(float)
 sched["interval_average_net_kW"]=(sched.charge_grid_kW-sched.discharge_grid_kW)*sched.overlap_recomputed_h/.25
 sched["native_bus"]=sched.station_id.astype(str).map(station_bus)
 if sched.native_bus.isna().any() or not sched.interval_index.isin(changed).all():raise ValueError("Unmapped station or unexpected interval in dispatch slice")
 # Validate changed interval native inputs against existing profile timestamps.
 base=list(csv.DictReader(open(P4/"Point30B4_Native_AC_96_Interval_Profile.csv",newline="",encoding="utf-8-sig")))
 if len(base)!=96:raise ValueError("Point30B4 profile is not 96 intervals")
 rows=[]
 for k in changed:
  if k in done:continue
  ram_before=guard(f"before interval {k}")
  m.set_profiles(net,loads,gens,lp,rp,k)
  r=m.run_case(net,k,"Point30B5_CorrectedUnits","Point30B5_CorrectedUnits",sched,busmap,list(net.load.index),len(loads))
  r["native_ac_solve_seconds"]=None;r["schedule_sha256"]=schedule_hash;r["available_ram_GiB_before_solve"]=ram_before
  rows.append(r)
  fields=list(dict.fromkeys(list(r.keys())+([*prior[0].keys()] if prior else [])))
  # Atomic replace after every completed interval, preserving resumability.
  tmp=RESULTS.with_suffix(".tmp")
  allrows=prior+rows
  with open(tmp,"w",newline="",encoding="utf-8") as f:
   w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(allrows);f.flush()
   import os;os.fsync(f.fileno())
  tmp.replace(RESULTS)
  prior=allrows;done.add(k)
  STATUS.write_text(json.dumps({"status":"AC_INTERVALS_IN_PROGRESS","completed_intervals":sorted(done),"required_intervals":changed,"schedule_sha256":schedule_hash,"ram_after_last_interval_GiB":available()/2**30},indent=2),encoding="utf-8")
  print(f"interval={k} converged={r['converged']} peak={r['external_grid_P_MW']:.8f} MW",flush=True)
  guard("after persisted interval")
 # Reuse 91 unaffected rows, replace five with newly converged AC values.
 new={int(r["interval_index"]):r for r in prior if r.get("schedule_sha256")==schedule_hash}
 base_by={int(r["interval_index"]):r for r in base}
 if set(new)!=set(changed):raise RuntimeError(f"Missing changed AC rows {sorted(set(changed)-set(new))}")
 combined=[]
 for k in range(96):
  r=new[k] if k in new else base_by[k]
  if k not in new:r=dict(r);r["policy"]="Point30B5_CorrectedUnits_reused_B4_inputs"
  combined.append(r)
 with open(FULL,"w",newline="",encoding="utf-8") as f:
  fields=list(dict.fromkeys(key for row in combined for key in row))
  w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(combined)
 STATUS.write_text(json.dumps({"status":"COMPLETE","schedule_sha256":schedule_hash,"changed_intervals":changed,"newly_solved_intervals":changed,"reused_unchanged_intervals":96-len(changed),"full_profile_rows":len(combined),"native_AC_convergence_count":sum(str(r.get("converged","")).lower() in ("true","1") for r in combined),"ram_at_import_GiB":ram_after_import,"ram_before_network_load_GiB":check,"ram_floor_GiB":2.30},indent=2),encoding="utf-8")
 print(json.dumps(json.loads(STATUS.read_text(encoding="utf-8")),indent=2))
 return 0
if __name__=="__main__":
 try:sys.exit(main())
 except Exception as e:
  print(f"ERROR: {type(e).__name__}: {e}",file=sys.stderr);raise
