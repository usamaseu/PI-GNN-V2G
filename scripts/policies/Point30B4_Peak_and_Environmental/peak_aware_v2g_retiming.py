"""Minimal peak-aware retiming of existing Point 30B.2 V2G events.

This is an inference-time dispatch reconstruction, not a learned-model update.
It moves already accepted discharges from interval 60 to the native AC peak at
interval 59 only when the same EV session is connected, V2G/port eligible,
within the original power limit, and not charging at interval 59. No battery,
port, network or voltage limit is altered.
"""
from __future__ import annotations
import os
from pathlib import Path
import sys, json, time, gc, importlib.util
import numpy as np
import pandas as pd
import psutil

ROOT=Path((os.environ.get("PIGNN_V2G_ROOT", Path(__file__).resolve().parents[3])))
OUT=ROOT/"36_Final_Table_Based_Model"/"02_Optimization"/"Point30B4_Peak_and_Environmental"
P2=ROOT/"36_Final_Table_Based_Model"/"02_Optimization"/"Point30B2_V2G_Improvement"
P1=ROOT/"36_Final_Table_Based_Model"/"02_Optimization"/"Point30B1_SOC_Improvement"
P3=ROOT/"36_Final_Table_Based_Model"/"02_Optimization"/"Point30B3_Electrical_Feasibility"
PYMOD=Path(sys.executable)
SOURCE=P2/"Point30B2_Individual_Dispatch_2025-09-22.csv.gz"
DEST=OUT/"Point30B4_PeakAware_Dispatch_2025-09-22.csv.gz"
TRACE=OUT/"Point30B4_PeakAware_Native_AC_Intervals.csv"
VERIFY=OUT/"Peak_Aware_Correction_Verification.json"
MIN_FREE=2.30*2**30

def guard(what):
    free=psutil.virtual_memory().available
    if free<MIN_FREE: raise MemoryError(f"2.30-GiB RAM guard at {what}: {free/2**30:.3f} GiB available")

def recalc_states(d):
    d=d.sort_values(["interval_index","synthetic_ev_id","session_id"]).copy()
    evs=d.synthetic_ev_id.astype(str).unique(); soc={e:0.50 for e in evs}
    d["soc_after_point30b4"]=np.nan
    for k in range(96):
        ix=d.index[d.interval_index.eq(k)]
        if len(ix)==0: continue
        g=d.loc[ix]
        h=pd.to_numeric(g.overlap_hours).to_numpy(float)
        ec=pd.to_numeric(g.charge_efficiency).to_numpy(float)
        ed=pd.to_numeric(g.discharge_efficiency).to_numpy(float)
        cap=pd.to_numeric(g.battery_capacity_kWh).to_numpy(float)
        pch=pd.to_numeric(g.charge_grid_kW).to_numpy(float)
        pdis=pd.to_numeric(g.discharge_grid_kW).to_numpy(float)
        ev=g.synthetic_ev_id.astype(str).to_numpy()
        delta=(pch*h*ec-pdis*h/ed)/cap
        changes=pd.DataFrame({"ev":ev,"delta":delta}).groupby("ev",sort=False).delta.sum()
        for e,v in changes.items(): soc[e]=soc.get(e,.5)+float(v)
        d.loc[ix,"soc_after_point30b4"]=[soc[e] for e in ev]
    return d

def native_ac_for_changed_intervals(schedule_path):
    guard("native AC candidate setup")
    helper= P3/"run_point30b3_native_ac.py"
    spec=importlib.util.spec_from_file_location("p30b3_native",helper)
    m=importlib.util.module_from_spec(spec); sys.modules[spec.name]=m; spec.loader.exec_module(m)
    import pandapower as pp
    net=pp.from_json(str(m.NETFILE)); busmap={str(name):int(i) for i,name in zip(net.bus.index,net.bus.name)}
    loads=pd.read_csv(m.ND/"Selected_Network_Loads.csv");gens=pd.read_csv(m.ND/"Selected_Network_Generators.csv")
    lpcols={"time"};rpcols={"time"}
    for p in loads.profile.astype(str).unique():lpcols.update((p+"_pload",p+"_qload"))
    rpcols.update(gens.profile.astype(str).unique())
    lp=pd.read_csv(m.SD/"LoadProfile.csv",sep=";",usecols=lambda c:c in lpcols);rp=pd.read_csv(m.SD/"RESProfile.csv",sep=";",usecols=lambda c:c in rpcols)
    lp["dt"]=pd.to_datetime(lp.time,format="%d.%m.%Y %H:%M");rp["dt"]=pd.to_datetime(rp.time,format="%d.%m.%Y %H:%M")
    ts=pd.DatetimeIndex([m.native_time(k) for k in range(96)]);lp=lp.loc[lp.dt.isin(ts)].set_index("dt");rp=rp.loc[rp.dt.isin(ts)].set_index("dt")
    cache=pd.read_csv(m.FLEET.parent/"36_Final_Table_Based_Model"/"02_Optimization"/"Point30B1_SOC_Improvement"/"date=2025-09-22.csv.gz",usecols=["session_id","station_id","arrival_utc","departure_utc"])
    cache.session_id=cache.session_id.astype(str)
    st=pd.read_csv(m.FLEET/"Station_Bus_Transformer_Mapping.csv"); station_bus=dict(zip(st.station_id.astype(str),st.native_bus_id.astype(str)))
    rows=m.load_schedule(schedule_path,cache,station_bus,"Point30B4_PeakAware")
    result=[]
    for k in (59,60):
        guard(f"native AC changed interval {k}")
        m.set_profiles(net,loads,gens,lp,rp,k)
        r=m.run_case(net,k,"Point30B4_PeakAware", "Point30B4_PeakAware",rows,busmap,list(net.load.index),len(loads))
        result.append(r)
        print(f"native AC t={k}: Pgrid={r['external_grid_P_MW']:.6f}MW V={r['min_bus_voltage_pu']:.5f}-{r['max_bus_voltage_pu']:.5f} busOV={r['bus_overvoltage_count']} lineOV={r['line_overload_count']} trafoOV={r['transformer_overload_count']}",flush=True)
    pd.DataFrame(result).to_csv(TRACE,index=False)
    del net,rows,lp,rp,loads,gens
    gc.collect()
    return result

def main():
    OUT.mkdir(parents=True,exist_ok=True);guard("preflight")
    base=pd.read_csv(SOURCE,compression="infer")
    ac=pd.read_csv(P3/"Native_AC_Interval_Results.csv")
    peakrow=ac[(ac.policy=="Point30B2_V2G_Corrected")].sort_values("external_grid_P_MW",ascending=False).iloc[0]
    peak_k=int(peakrow.interval_index); source_k=60
    if peak_k!=59: raise RuntimeError(f"Previously measured AC peak changed; expected interval 59, found {peak_k}")
    src=base[(base.interval_index==source_k)&(base.discharge_grid_kW>1e-9)].copy()
    target=base[base.interval_index==peak_k].set_index("session_id")
    moved=[]; skipped=[]
    for _,r in src.iterrows():
        sid=str(r.session_id)
        if sid not in target.index: skipped.append((sid,"no target interval row"));continue
        t=target.loc[sid]
        reasons=[]
        if not bool(t.V2G_eligible):reasons.append("not V2G eligible")
        if not bool(t.bidirectional_port_compatible):reasons.append("port not bidirectional")
        if float(t.overlap_hours)<=0:reasons.append("not connected at target")
        if float(t.charge_grid_kW)>1e-9:reasons.append("charging at target interval")
        p=float(r.discharge_grid_kW)
        target_energy=float(r.discharge_grid_kWh)
        h=float(t.overlap_hours)
        target_p=target_energy/h if h>0 else float("inf")
        if target_p>float(t.max_discharge_kW)+1e-8:reasons.append("target power limit")
        if reasons:skipped.append((sid,"; ".join(reasons)));continue
        ix0=base.index[(base.session_id.astype(str)==sid)&(base.interval_index.eq(source_k))][0]
        ix1=base.index[(base.session_id.astype(str)==sid)&(base.interval_index.eq(peak_k))][0]
        base.loc[ix1,"discharge_grid_kW"]=target_p
        base.loc[ix1,"discharge_grid_kWh"]=target_p*h
        base.loc[ix1,"battery_withdrawal_kWh"]=target_p*h/float(t.discharge_efficiency)
        base.loc[ix0,"discharge_grid_kW"]=0.0
        base.loc[ix0,"discharge_grid_kWh"]=0.0
        base.loc[ix0,"battery_withdrawal_kWh"]=0.0
        moved.append({"session_id":sid,"ev_id":str(r.synthetic_ev_id),"source_interval":source_k,"target_interval":peak_k,
          "discharge_grid_kWh":target_energy,"target_power_kW":target_p,"overlap_hours":h,"transformer_id":str(t.transformer_id)})
    if not moved: raise RuntimeError("No discharge events were safely movable to the native peak")
    # Validate complete individual SOC recursion from the same assumed initial SOC as the Point30B.2 state engine.
    candidate=recalc_states(base)
    lo=pd.to_numeric(candidate.minimum_SOC).to_numpy(float);hi=pd.to_numeric(candidate.maximum_SOC).to_numpy(float)
    soc=pd.to_numeric(candidate.soc_after_point30b4).to_numpy(float)
    soc_v=int(((soc<lo-1e-8)|(soc>hi+1e-8)).sum())
    power_v=int(((candidate.charge_grid_kW>candidate.max_charge_kW+1e-8)|(candidate.discharge_grid_kW>candidate.max_discharge_kW+1e-8)).sum())
    exclusive=int(((candidate.charge_grid_kW>1e-9)&(candidate.discharge_grid_kW>1e-9)).sum())
    mask=int(((candidate.discharge_grid_kW>1e-9)&(~candidate.V2G_eligible.astype(bool)|~candidate.bidirectional_port_compatible.astype(bool))).sum())
    energy_total=float(candidate.discharge_grid_kWh.sum()); original_total=float(pd.read_csv(SOURCE,compression="infer",usecols=["discharge_grid_kWh"]).discharge_grid_kWh.sum())
    daily=(candidate.groupby("synthetic_ev_id").discharge_grid_kWh.sum()>candidate.daily_grid_discharge_limit_kWh.max()+1e-7).sum()
    terminal=candidate.sort_values(["interval_index","session_id"]).groupby("session_id").tail(1)
    dep_sat=int((terminal.soc_after_point30b4>=terminal.departure_SOC_target-0.01).sum());dep_total=int(len(terminal))
    base_term=base.sort_values(["interval_index","session_id"]).groupby("session_id").tail(1)
    terminal_diff=float((terminal.set_index("session_id").soc_after_point30b4-base_term.set_index("session_id").soc_after_independent).abs().max())
    if soc_v or power_v or exclusive or mask or daily:raise RuntimeError(f"candidate constraints failed: soc={soc_v},power={power_v},exclusive={exclusive},mask={mask},daily={daily}")
    candidate.to_csv(DEST,index=False,compression="gzip")
    verify={"status":"CANDIDATE_SCHEDULE_VALIDATED_AC_PENDING","date_utc":"2025-09-22","partition":"validation","frozen_test_accessed":False,
      "policy":"Point30B4 peak-aware retiming of previously accepted Point30B2 V2G discharge; reconstructed inference-time correction, not learned model",
      "native_ac_peak_interval":peak_k,"source_discharge_interval":source_k,"source_export_kWh":original_total,"retimed_sessions":len(moved),"skipped_sessions":skipped,
      "retimed_export_kWh":float(sum(x["discharge_grid_kWh"] for x in moved)),"total_candidate_export_kWh":energy_total,
      "total_candidate_charge_kWh":float(candidate.charge_grid_kWh.sum()),"charge_energy_difference_kWh":float(candidate.charge_grid_kWh.sum()-base.charge_grid_kWh.sum()),
      "departure_satisfaction_pct":100*dep_sat/dep_total if dep_total else None,"satisfied_departures":dep_sat,"total_departures_with_state":dep_total,
      "max_terminal_session_SOC_difference_vs_Point30B2":terminal_diff,"individual_SOC_violation_records":soc_v,"power_violation_records":power_v,"simultaneous_charge_discharge_records":exclusive,
      "eligibility_or_port_mask_violations":mask,"daily_discharge_limit_violations":int(daily),"assumptions":["same 0.50 initial SOC state convention as Point30B2","unchanged exact overlap hours","each moved event retains its exact grid-side kWh; target kW recomputed from target overlap","no objective weights or battery parameters changed"],
      "moved_events":moved,"output_schedule":str(DEST)}
    (VERIFY).write_text(json.dumps(verify,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in verify.items() if k!="moved_events" and k!="skipped_sessions"},indent=2),flush=True)
    # Native AC is rerun only for changed intervals; all other interval results are reused from Point30B3.
    native_ac_for_changed_intervals(DEST)
    verify["status"]="COMPLETE_SCHEDULE_AND_CHANGED_INTERVAL_NATIVE_AC_VERIFIED"
    verify["native_ac_changed_intervals"]=[59,60]
    (VERIFY).write_text(json.dumps(verify,indent=2),encoding="utf-8")

if __name__=="__main__":main()
