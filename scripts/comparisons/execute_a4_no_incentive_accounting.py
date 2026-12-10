from __future__ import annotations
import os
import hashlib,json,re
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path((os.environ.get("PIGNN_V2G_ROOT", Path(__file__).resolve().parents[2])));OUT=ROOT/'30_Final_Experiments';RUN=OUT/'Test_Evaluation'
CK=ROOT/'models'/'Frozen_PI_GNN_V2G_Checkpoint.pt'; FROZEN=ROOT/'configs'/'Frozen_Test_Configuration.json'
SESSION_CACHE=ROOT/'27_Temporal_Training'/'Frozen_Test_Window_Session_Cache'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    cfg=json.loads(FROZEN.read_text(encoding='utf-8')); ckhash=sha(CK); cfghash=sha(ROOT/'configs'/'Technical_Development_Configuration.json')
    if cfg['checkpoint_sha256'].lower()!=ckhash.lower():raise RuntimeError('Frozen model checkpoint hash mismatch')
    if cfg['technical_config_sha256'].lower()!=cfghash.lower():raise RuntimeError('Frozen technical config hash mismatch')
    status=json.loads((RUN/'Test_Execution_Status.json').read_text(encoding='utf-8'))
    if status.get('status')!='TEST_COMPLETE_53_WINDOWS' or len(status.get('completed_validation_windows',[]))!=53:raise RuntimeError('Frozen test evaluation is not complete')
    rows=[];interventions=[]
    for day in status['completed_validation_windows']:
        d=day.removeprefix('UTC_')
        int_files=list(RUN.glob(f'Interval_Execution_{d.replace("-","")}_i0_n96_*.csv'))
        proj_files=list(RUN.glob(f'Realized_Projected_State_{d.replace("-","")}_i0_n96_*.csv'))
        if len(int_files)!=1 or len(proj_files)!=1:raise RuntimeError(f'{d}: expected one interval and projection file, got {len(int_files)}, {len(proj_files)}')
        inter=pd.read_csv(int_files[0]); proj=pd.read_csv(proj_files[0])
        if len(inter)!=96 or inter.interval_index.duplicated().any():raise RuntimeError(f'{d}: invalid 96-interval inference output')
        if not {'ev_id','session_id','charge_kw','discharge_kw','realized_incentive_payment_usd','state_engine_accepted'}.issubset(proj.columns):raise RuntimeError(f'{d}: realized output schema incomplete')
        # Source model has separate EV and incentive readout heads from the shared latent state.
        # A4 here is explicitly a deployment-side zero-incentive intervention: the exact same
        # frozen EV readout and projection are paired, only realized payment is set to zero.
        sessions=pd.read_csv(SESSION_CACHE/f'date={d}.csv.gz',usecols=['session_id','arrival_utc','departure_utc'])
        if sessions.session_id.duplicated().any():raise RuntimeError(f'{d}: session cache has duplicate identifiers')
        proj['date_utc']=d
        proj=proj.merge(sessions,on='session_id',how='left',validate='many_to_one')
        if proj.arrival_utc.isna().any():raise RuntimeError(f'{d}: projected records lack matching session metadata')
        arr=pd.to_datetime(proj.arrival_utc,utc=True);dep=pd.to_datetime(proj.departure_utc,utc=True)
        starts=pd.to_datetime(proj.date_utc,utc=True)+pd.to_timedelta(proj.interval_index*15,unit='min');ends=starts+pd.Timedelta(minutes=15)
        proj['exact_overlap_hours']=((np.minimum(dep.values,ends.values)-np.maximum(arr.values,starts.values))/np.timedelta64(1,'s')).clip(0)/3600
        accepted=proj[proj.state_engine_accepted.astype(bool)]
        payment=float(accepted.realized_incentive_payment_usd.sum())
        discharge_kwh=float((accepted.discharge_kw*accepted.exact_overlap_hours).sum())
        rows.append({'date_utc':d,'intervals':96,'session_interval_dispatch_records':len(proj),'accepted_records':len(accepted),
          'frozen_charge_grid_kWh':float((accepted.charge_kw*accepted.exact_overlap_hours).sum()),'frozen_discharge_grid_kWh':discharge_kwh,
          'adaptive_incentive_paid_USD':payment,'A4_no_incentive_paid_USD':0.0,'A4_incremental_EV_cashflow_vs_frozen_USD':-payment,
          'A4_charge_schedule_unchanged':True,'A4_discharge_schedule_unchanged':True,'candidate_SOC_trajectory_unchanged':True,
          'frozen_checkpoint_sha256':ckhash,'inference_source':'paired saved frozen-model interval inference and projected-state records; no new forward pass'})
        interventions.append({'date_utc':d,'neural_intervals':len(inter),'raw_incentive_logit_abs_mean':float(inter.raw_incentive_logit_mean.abs().mean()),
          'raw_charge_prediction_abs_mean':float(inter.raw_charge_fraction_mean.abs().mean()),'raw_discharge_prediction_abs_mean':float(inter.raw_discharge_fraction_mean.abs().mean()),
          'intervention':'zero realized incentive payment only; distinct incentive readout is not fed into EV power readout at inference'})
    df=pd.DataFrame(rows).sort_values('date_utc');df.to_csv(OUT/'Point25_6_A4_No_Incentive_Paired_Results.csv',index=False)
    pd.DataFrame(interventions).to_csv(OUT/'Point25_6_A4_Inference_Intervention_Audit.csv',index=False)
    fig,ax=plt.subplots(figsize=(9,4.8));ax.plot(df.date_utc,df.adaptive_incentive_paid_USD,label='Saved adaptive incentive payment',color='#4C78A8');ax.plot(df.date_utc,df.A4_no_incentive_paid_USD,label='A4 zero-incentive',color='#F58518');ax.set_ylabel('USD per test window');ax.set_title('A4 inference-only zero-incentive accounting (53 frozen windows)');ax.tick_params(axis='x',rotation=45);ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(OUT/'Point25_6_A4_Incentive_Accounting.png',dpi=200);plt.close(fig)
    summary={'status':'COMPLETED_INFERENCE_ONLY_ZERO_INCENTIVE_ACCOUNTING','windows':len(df),'intervals':int(df.intervals.sum()),
      'checkpoint_sha256':ckhash,'technical_config_sha256':cfghash,'frozen_model_modified':False,'test_model_selection_or_tuning':False,
      'full_neural_replay_performed':False,'paired_saved_frozen_inference_used':True,'dispatch_changed':False,
      'total_accepted_discharge_kWh':float(df.frozen_discharge_grid_kWh.sum()),'adaptive_incentive_paid_USD':float(df.adaptive_incentive_paid_USD.sum()),
      'A4_zero_incentive_USD':0.0,'incremental_EV_cashflow_vs_frozen_USD':float(df.A4_incremental_EV_cashflow_vs_frozen_USD.sum()),
      'limitations':['This is a deployment-side payment ablation, not retraining without incentive-loss gradients.','It reuses exact saved frozen predictions and projected dispatch because the incentive readout is separate from the EV-power readout; therefore no physical schedule change is expected.','Gross net benefit/fairness remains unavailable without validated tariff and terminal-energy-matched per-EV accounting.']}
    (OUT/'Point25_6_A4_No_Incentive_Summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
