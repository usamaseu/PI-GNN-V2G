from __future__ import annotations
import os
import json,hashlib
from pathlib import Path
import pandas as pd
ROOT=Path((os.environ.get("PIGNN_V2G_ROOT", Path(__file__).resolve().parents[2])));OUT=ROOT/'30_Final_Experiments';RES=OUT/'Reconstructed_Baseline_Results'
MS=['B1_UNCONTROLLED','B2_G2V_TOU','B3_RULE_V2G','B4_E_P','B5_CONTRACT_V2G','A6_UNIFORM_DISPATCH']
COLS=['session_id','interval_index','charge_grid_kW','discharge_grid_kW','charge_grid_kWh','discharge_grid_kWh']
def main():
 st=json.loads((OUT/'Point25_5_Baseline_Execution_Status.json').read_text(encoding='utf-8'));dates=st['completed_dates']
 cfg=hashlib.sha256((OUT/'Point25_5_Reconstructed_Baseline_Configuration.json').read_bytes()).hexdigest()
 rows=[]
 for day in dates:
  b1=pd.read_csv(RES/f'B1_UNCONTROLLED_{day}_Dispatch.csv',usecols=COLS)
  for method in MS[1:]:
   x=pd.read_csv(RES/f'{method}_{day}_Dispatch.csv',usecols=COLS)
   z=b1.merge(x,on=['session_id','interval_index'],how='outer',indicator=True,suffixes=('_b1','_x'),validate='one_to_one')
   if not z._merge.eq('both').all():raise RuntimeError(f'{day}/{method}: session interval key mismatch')
   dc=(z.charge_grid_kW_b1-z.charge_grid_kW_x).abs();dd=(z.discharge_grid_kW_b1-z.discharge_grid_kW_x).abs()
   rows.append({'date_utc':day,'method':method,'config_sha256':cfg,'session_interval_keys':len(z),
    'charge_differing_records_gt_1e-9':int(dc.gt(1e-9).sum()),'discharge_differing_records_gt_1e-9':int(dd.gt(1e-9).sum()),
    'charge_schedule_L1_kWh':float((z.charge_grid_kWh_x-z.charge_grid_kWh_b1).abs().sum()),
    'discharge_schedule_L1_kWh':float((z.discharge_grid_kWh_x-z.discharge_grid_kWh_b1).abs().sum()),
    'aggregate_charge_delta_kWh':float((z.charge_grid_kWh_x-z.charge_grid_kWh_b1).sum()),
    'aggregate_discharge_delta_kWh':float((z.discharge_grid_kWh_x-z.discharge_grid_kWh_b1).sum())})
  del b1
 df=pd.DataFrame(rows);df.to_csv(OUT/'Point25_6_All_Window_Schedule_Differences_vs_B1.csv',index=False)
 ag=df.groupby('method').agg(
  windows=('date_utc','nunique'),session_interval_keys=('session_interval_keys','sum'),
  windows_with_any_charge_shift=('charge_differing_records_gt_1e-9',lambda x:int((x>0).sum())),
  windows_with_any_discharge_shift=('discharge_differing_records_gt_1e-9',lambda x:int((x>0).sum())),
  charge_schedule_L1_kWh=('charge_schedule_L1_kWh','sum'),discharge_schedule_L1_kWh=('discharge_schedule_L1_kWh','sum'),
  aggregate_charge_delta_abs_kWh=('aggregate_charge_delta_kWh',lambda x:float(x.abs().sum())),
  aggregate_discharge_delta_abs_kWh=('aggregate_discharge_delta_kWh',lambda x:float(x.abs().sum()))).reset_index()
 ag.to_csv(OUT/'Point25_6_All_Window_Schedule_Difference_Summary.csv',index=False)
 print(ag.to_string(index=False))
if __name__=='__main__':main()
