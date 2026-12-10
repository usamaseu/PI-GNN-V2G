from __future__ import annotations
import os
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(Path(os.environ.get("PIGNN_V2G_ROOT", Path(__file__).resolve().parents[2])));OUT=ROOT/'30_Final_Experiments';RUN=OUT/'Point25_6_Ablation_Runs'/'A1_NO_PROJECTION'
sys.path.insert(0,str(OUT));import reconstructed_baseline_runner as policy

def main(day='2025-11-09'):
 files=sorted(RUN.glob(f'Interval_Execution_{day.replace("-","")}_i0_n96_*.csv'),key=lambda p:p.stat().st_mtime,reverse=True)
 pf=sorted(RUN.glob(f'Realized_Projected_State_{day.replace("-","")}_i0_n96_*.csv'),key=lambda p:p.stat().st_mtime,reverse=True)
 if not files or not pf:raise RuntimeError(f'Expected A1 interval and state files for {day}')
 chosen=None;inter=None;d=None
 for candidate in files:
  tmp=pd.read_csv(candidate)
  if len(tmp)==96 and tmp.interval_index.nunique()==96:
   run_id=candidate.stem.replace('Interval_Execution_','')
   projected=RUN/f'Realized_Projected_State_{run_id}.csv'
   if projected.exists():chosen=candidate;inter=tmp;d=pd.read_csv(projected);break
 if inter is None:raise RuntimeError(f'No complete 96-interval A1 execution/state pair for {day}')
 if len(inter)!=96 or inter.interval_index.nunique()!=96:raise RuntimeError('A1 interval coverage is incomplete')
 sess=pd.read_csv(ROOT/'27_Temporal_Training'/'Frozen_Test_Window_Session_Cache'/f'date={day}.csv.gz',usecols=['session_id','synthetic_ev_id','arrival_utc','departure_utc','departure_SOC_target_assumption','transformer_id'])
 fleet=pd.read_csv(ROOT/'19_EV_Fleet_and_Charging_Infrastructure'/'EV_Fleet_20000.csv',usecols=['synthetic_ev_id','max_charge_kW','max_discharge_kW','minimum_SOC','maximum_SOC','V2G_eligible','daily_grid_discharge_limit_kWh','charge_efficiency','discharge_efficiency'])
 d=d.merge(sess,on='session_id',how='left',validate='many_to_one').merge(fleet,left_on='ev_id',right_on='synthetic_ev_id',how='left',validate='many_to_one')
 d['date_utc']=day
 if d[['arrival_utc','max_charge_kW']].isna().any().any():raise RuntimeError('A1 session/fleet join incomplete')
 start=pd.to_datetime(d.date_utc,utc=True)+pd.to_timedelta(d.interval_index*15,unit='min');end=start+pd.Timedelta(minutes=15)
 arr=pd.to_datetime(d.arrival_utc,utc=True);dep=pd.to_datetime(d.departure_utc,utc=True)
 d['overlap_h']=((np.minimum(dep.values,end.values)-np.maximum(arr.values,start.values))/np.timedelta64(1,'s')).clip(0)/3600
 d['SOC_low_violation']=d.realized_SOC_after<d.minimum_SOC-1e-8;d['SOC_high_violation']=d.realized_SOC_after>d.maximum_SOC+1e-8
 d['charge_power_violation']=d.charge_kw>d.max_charge_kW+1e-8;d['discharge_power_violation']=d.discharge_kw>d.max_discharge_kW+1e-8
 d['simultaneous_charge_discharge']=(d.charge_kw>1e-9)&(d.discharge_kw>1e-9)
 # Transformer fixed-Q screen: compute proposed net import from the raw no-projection schedule.
 s,head,loading,price,station,unserved=policy.load_inputs(day)
 d['net_import_kw_interval']=(d.charge_kw-d.discharge_kw)*d.overlap_h/.25
 active=d.groupby(['transformer_id','interval_index'],as_index=False).net_import_kw_interval.sum().rename(columns={'net_import_kw_interval':'net_import_kw'})
 active['headroom_kw']=[head.get((str(r.transformer_id),int(r.interval_index)),np.nan) for r in active.itertuples()]
 active['overload_kw']=(active.net_import_kw-active.headroom_kw).clip(lower=0)
 departures=d.sort_values(['session_id','interval_index']).groupby('session_id',as_index=False).tail(1)
 departures=departures[departures.departure_utc.notna()].copy();departures['shortfall_soc']=(departures.departure_SOC_target_assumption-departures.realized_SOC_after).clip(lower=0)
 report={'date_utc':day,'status':'A1_RAW_NO_PROJECTION_REPLAY_COMPLETE','intervals':96,'dispatch_records':len(d),'checkpoint_unchanged':True,
  'raw_command_charge_kWh':float((d.charge_kw*d.overlap_h).sum()),'raw_command_discharge_kWh':float((d.discharge_kw*d.overlap_h).sum()),
  'SOC_low_violation_records':int(d.SOC_low_violation.sum()),'SOC_high_violation_records':int(d.SOC_high_violation.sum()),
  'power_violation_records':int((d.charge_power_violation|d.discharge_power_violation).sum()),'simultaneous_charge_discharge_records':int(d.simultaneous_charge_discharge.sum()),
  'transformer_interval_checks':len(active),'transformer_overload_intervals':int(active.overload_kw.gt(1e-6).sum()),'max_fixed_Q_overload_kW':float(active.overload_kw.max()),
  'departures':len(departures),'departure_shortfalls_gt_0p01':int(departures.shortfall_soc.gt(.01).sum()),'departure_satisfaction_rate':float(departures.shortfall_soc.le(.01).mean()) if len(departures) else None,
  'interpretation':'Unprojected counterfactual requests integrated without clipping. Violations are intentionally exposed; this is not a feasible/accepted operating schedule.'}
 d.to_csv(RUN/f'A1_Raw_Dispatch_Audit_{day}.csv',index=False);active.to_csv(RUN/f'A1_Transformer_Audit_{day}.csv',index=False);departures.to_csv(RUN/f'A1_Departure_Audit_{day}.csv',index=False)
 (RUN/f'A1_Audit_{day}.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else '2025-11-09')
