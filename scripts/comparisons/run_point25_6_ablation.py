"""Frozen-weight A1 raw-dispatch or A4 no-incentive inference intervention."""
from __future__ import annotations
import os
import argparse,sys,hashlib
from pathlib import Path
import torch
ROOT=Path((os.environ.get("PIGNN_V2G_ROOT", Path(__file__).resolve().parents[2])));OUT=ROOT/'30_Final_Experiments';TRAIN=ROOT/'27_Temporal_Training'
sys.path.insert(0,str(OUT));sys.path.insert(0,str(TRAIN))
import test_temporal_pignn as evaluator
import train_temporal_pignn as base

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['A1_NO_PROJECTION','A4_NO_INCENTIVE'],required=True);ap.add_argument('--date',required=True);ap.add_argument('--device',default='cuda:0');a=ap.parse_args()
    out=OUT/'Point25_6_Ablation_Runs'/a.mode;out.mkdir(parents=True,exist_ok=True)
    evaluator.OUT=out;evaluator.STATUS=out/'Ablation_Window_Status.json'
    original_run=base.run_slice;original_solver=base.solve_sparse_projection;original_checkpoint=base.checkpoint
    def run_with_intervention(*args,**kwargs):
        original_prepare=base.prepare
        def prepared(*pa,**pk):
            ctx=original_prepare(*pa,**pk)
            if a.mode=='A1_NO_PROJECTION':
                engine=ctx['engine'];old_step=engine.step
                def unconstrained_step(start,interval_hours,active_sessions,dispatch=None):
                    dispatch=dispatch or {}
                    # Refresh connection bookkeeping with zero-energy transitions, then
                    # apply raw scaled commands without projection or SOC clipping.
                    outrows=old_step(start,interval_hours,active_sessions,{})
                    bysid={str(x['session_id']):x for x in active_sessions if x.get('assigned',True)}
                    for sid,row in bysid.items():
                        req=dispatch.get(sid,{})
                        pc=float(req.get('p_charge_grid_kw',0.));pd=float(req.get('p_discharge_grid_kw',0.))
                        ev=str(row['synthetic_ev_id']);state=engine.states[ev]
                        aa=row['arrival_utc'];bb=row['departure_utc']
                        aa=aa if hasattr(aa,'timestamp') else __import__('datetime').datetime.fromisoformat(str(aa).replace('Z','+00:00'))
                        bb=bb if hasattr(bb,'timestamp') else __import__('datetime').datetime.fromisoformat(str(bb).replace('Z','+00:00'))
                        lo=max(start.timestamp(),aa.timestamp());hi=min(start.timestamp()+interval_hours*3600,bb.timestamp())
                        ov=max(0.,(hi-lo)/3600.)
                        gc=pc*ov;gd=pd*ov;bc=gc*state.eta_charge;bd=gd/max(state.eta_discharge,1e-12)
                        state.soc+=(bc-bd)/state.capacity_kwh
                        state.cumulative_charge_grid_kwh+=gc;state.cumulative_charge_battery_kwh+=bc
                        state.cumulative_discharge_grid_kwh+=gd;state.cumulative_discharge_battery_kwh+=bd
                        state.daily_discharge_grid_kwh+=gd;state.last_p_charge_grid_kw=pc;state.last_p_discharge_grid_kw=pd
                    return outrows
                engine.step=unconstrained_step
            return ctx
        base.prepare=prepared
        if a.mode=='A1_NO_PROJECTION':
            def no_projection(x,**kwargs):
                # Input request bounds are the already scaled, exclusive individual commands.
                c=x.p_charge_max_kw.reshape(-1,1)*x.connected
                d=x.p_discharge_max_kw.reshape(-1,1)*x.connected*x.v2g_eligible.reshape(-1,1)
                return {'success':True,'status':'A1_RAW_NO_PROJECTION','p_charge_kw':c,'p_discharge_kw':d,'objective':float(0.)}
            base.solve_sparse_projection=no_projection
        else:
            def zero_incentive_checkpoint(fn,*xs,**kw):
                ev,inc=original_checkpoint(fn,*xs,**kw)
                return ev,torch.zeros_like(inc)
            base.checkpoint=zero_incentive_checkpoint
        try:return original_run(*args,**kwargs)
        finally:
            base.prepare=original_prepare;base.solve_sparse_projection=original_solver;base.checkpoint=original_checkpoint
    base.run_slice=run_with_intervention
    sys.argv=[str(OUT/'test_temporal_pignn.py'),'--date',a.date,'--device',a.device]
    evaluator.main()
if __name__=='__main__':main()
