from __future__ import annotations
import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path((os.environ.get("PIGNN_V2G_ROOT", Path(__file__).resolve().parents[2]))); OUT=ROOT/'30_Final_Experiments'; RES=OUT/'Reconstructed_Baseline_Results'
sys.path.insert(0,str(OUT))
import reconstructed_baseline_runner as runner

def main():
    day='2025-11-09'
    methods=runner.METHODS
    s,head,loading,price,station,n_unserved=runner.load_inputs(day)
    proposals=[]; realized=[]; method_summary=[]
    for m in methods:
        f,d,r,p=runner.run_method(m,day,s,head,loading,price,station,n_unserved,diagnostic=True)
        p['transformer_screen_charge_grid_kW']=f.charge_grid_kW.to_numpy()
        p['transformer_screen_discharge_grid_kW']=f.discharge_grid_kW.to_numpy()
        p['screen_charge_reduction_kW']=(p.proposed_charge_grid_kW_before_transformer_screen-p.transformer_screen_charge_grid_kW).clip(lower=0)
        p['screen_discharge_reduction_kW']=(p.proposed_discharge_grid_kW_before_transformer_screen-p.transformer_screen_discharge_grid_kW).clip(lower=0)
        old=pd.read_csv(RES/f'{m}_{day}_Dispatch.csv')
        keys=['session_id','interval_index']
        chk=f.merge(old[keys+['charge_grid_kW','discharge_grid_kW']],on=keys,suffixes=('_rerun','_saved'),validate='one_to_one')
        if len(chk)!=len(f):raise RuntimeError(f'{m}: saved/rerun dispatch keys differ')
        max_replay=max(float((chk.charge_grid_kW_rerun-chk.charge_grid_kW_saved).abs().max()),float((chk.discharge_grid_kW_rerun-chk.discharge_grid_kW_saved).abs().max())) if len(chk) else 0.
        if max_replay>1e-8:raise RuntimeError(f'{m}: deterministic replay differs from saved frozen run ({max_replay})')
        proposals.append(p);realized.append(f)
        method_summary.append({'method':m,'sessions':len(f),'proposed_charge_kWh':float((p.proposed_charge_grid_kW_before_transformer_screen*p.overlap_hours).sum()),
          'proposed_discharge_kWh':float((p.proposed_discharge_grid_kW_before_transformer_screen*p.overlap_hours).sum()),
          'realized_charge_kWh':float(f.charge_grid_kWh.sum()),'realized_discharge_kWh':float(f.discharge_grid_kWh.sum()),
          'transformer_screen_charge_reduction_kWh':float((p.screen_charge_reduction_kW*p.overlap_hours).sum()),
          'proposed_vs_realized_changed_records':int((((p.proposed_charge_grid_kW_before_transformer_screen-p.transformer_screen_charge_grid_kW).abs()>1e-9) | ((p.proposed_discharge_grid_kW_before_transformer_screen-p.transformer_screen_discharge_grid_kW).abs()>1e-9)).sum()),
          'mapped_base_stress_intervals_ge_80pct':int(sum(v>=.8 for (_,ki),v in loading.items())),
          'positive_fixed_Q_import_headroom_records':int((p.fixed_Q_import_headroom_kW>1e-9).sum()),'replay_max_power_difference_kW':max_replay})
    allp=pd.concat(proposals,ignore_index=True)
    allp.to_csv(OUT/'Point25_6_Policy_Proposal_vs_Transformer_Screen_20251109.csv',index=False)
    sm=pd.DataFrame(method_summary);sm.to_csv(OUT/'Point25_6_Policy_Equivalence_Diagnostic.csv',index=False)
    base=realized[0][['session_id','interval_index','charge_grid_kW','discharge_grid_kW','charge_grid_kWh','discharge_grid_kWh']].rename(columns={'charge_grid_kW':'B1_charge','discharge_grid_kW':'B1_discharge','charge_grid_kWh':'B1_charge_kWh','discharge_grid_kWh':'B1_discharge_kWh'})
    pair=[]
    for m,f in zip(methods[1:],realized[1:]):
        z=base.merge(f[['session_id','interval_index','charge_grid_kW','discharge_grid_kW','charge_grid_kWh','discharge_grid_kWh']],on=['session_id','interval_index'],validate='one_to_one')
        pair.append({'method':m,'session_interval_keys':len(z),'charge_differing_records':int((z.charge_grid_kW-z.B1_charge).abs().gt(1e-9).sum()),
          'discharge_differing_records':int((z.discharge_grid_kW-z.B1_discharge).abs().gt(1e-9).sum()),
          'charge_schedule_L1_kWh':float((z.charge_grid_kWh-z.B1_charge_kWh).abs().sum()),
          'discharge_schedule_L1_kWh':float((z.discharge_grid_kWh-z.B1_discharge_kWh).abs().sum()),
          'aggregate_charge_delta_kWh':float(z.charge_grid_kWh.sum()-z.B1_charge_kWh.sum()),
          'aggregate_discharge_delta_kWh':float(z.discharge_grid_kWh.sum()-z.B1_discharge_kWh.sum())})
    pd.DataFrame(pair).to_csv(OUT/'Point25_6_Realized_Schedule_Pairwise_Differences_20251109.csv',index=False)
    print(sm.to_string(index=False));print(pd.DataFrame(pair).to_string(index=False))

if __name__=='__main__':main()
