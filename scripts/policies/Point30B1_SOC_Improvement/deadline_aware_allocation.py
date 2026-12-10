"""Deadline-aware, transformer-coupled allocation for one validation window.

This is a deterministic inference-time allocation correction, not a new trained
PI-GNN model. It consumes previously saved model power requests, raises them only
to the minimum target-SOC rate needed over remaining exact port-feasible time,
then allocates shared transformer headroom by least slack. All outputs are
recomputed from individual states; nothing is clipped after state updates.
"""
from __future__ import annotations

import math
import time
import numpy as np
import pandas as pd


def run_deadline_candidate(day, sessions, headroom, model_requests, unserved_count):
    t0 = time.perf_counter()
    s = sessions.copy().reset_index(drop=True)
    n = len(s)
    ev_soc = {str(e): .50 for e in s.synthetic_ev_id.unique()}
    daily_export = {str(e): 0. for e in s.synthetic_ev_id.unique()}
    remaining = {}
    for r in s.itertuples(index=False):
        sid = str(r.session_id); ev = str(r.synthetic_ev_id)
        cap = float(r.battery_capacity_kWh); eta = float(r.charge_efficiency)
        target = float(r.departure_SOC_target); initial = ev_soc[ev]
        target_grid = max(0., (target-initial)*cap/eta)
        known = float(r.requested_energy_known_to_model) if pd.notna(r.requested_energy_known_to_model) else 0.
        upper = max(0., (float(r.maximum_SOC)-initial)*cap/eta)
        remaining[sid] = min(upper, max(target_grid, known))

    # Port-feasible overlap is supplied by the existing verified loader.
    overlaps = s[[f"portov_{k}" for k in range(96)]].to_numpy(dtype=np.float64, copy=False)
    requests = model_requests.set_index(["interval_index", "session_id"], drop=False)
    rows=[]; departures=[]; departed=set(); violation_counts={"soc":0,"power":0,"exclusive":0,"daily_export":0,"transformer_intervals":0}
    max_overload=0.; transformer_net=[]
    for k in range(96):
        active_idx=np.flatnonzero(overlaps[:,k] > 1e-12)
        reqs=[]
        # Generate individual physically bounded requests and compute least slack.
        for i in active_idx:
            r=s.iloc[i]; sid=str(r.session_id); ev=str(r.synthetic_ev_id)
            h=float(overlaps[i,k]); cap=float(r.battery_capacity_kWh); eta=float(r.charge_efficiency)
            soc=ev_soc[ev]; max_soc=float(r.maximum_SOC); target=float(r.departure_SOC_target)
            future=float(overlaps[i,k:].sum())
            target_gap=max(0.,(target-soc)*cap/eta)
            required_rate=target_gap/max(future,1e-12)
            max_power=float(r.max_charge_kW)
            request_row=requests.loc[(k,sid)] if (k,sid) in requests.index else None
            if isinstance(request_row,pd.DataFrame): request_row=request_row.iloc[0]
            neural_charge=float(request_row.charge_kw) if request_row is not None else 0.
            neural_discharge=float(request_row.discharge_kw) if request_row is not None else 0.
            power=min(max_power, remaining[sid]/max(h,1e-12),
                      max(0.,(max_soc-soc)*cap/(eta*max(h,1e-12))))
            # Deadline-aware floor is limited by existing physical/request caps.
            charge=min(power,max(neural_charge,required_rate))
            eligible=bool(r.V2G_eligible) and bool(r.bidirectional_port_compatible)
            dis=0.
            if eligible and neural_discharge>0:
                dis=min(neural_discharge,float(r.max_discharge_kW),
                        max(0.,float(r.daily_grid_discharge_limit_kWh)-daily_export[ev])/max(h,1e-12),
                        max(0.,(soc-float(r.minimum_SOC))*cap*float(r.discharge_efficiency)/max(h,1e-12)))
            if dis>1e-12: charge=0.
            # Negative slack means even max-rate charging cannot meet target.
            slack=future-max(0.,target_gap)/max(max_power*eta,1e-12)
            tr=str(r.transformer_id)
            reqs.append({"i":int(i),"r":r,"sid":sid,"ev":ev,"h":h,"tr":tr,
                         "charge":charge,"discharge":dis,"slack":slack})

        bytr={}
        for q in reqs: bytr.setdefault(q["tr"],[]).append(q)
        for tr, group in bytr.items():
            cap_kw=float(headroom.get((tr,k),0.))
            # Preserve accepted model V2G requests first, bounded by state.
            for q in group:
                q["discharge"]=min(q["discharge"],cap_kw+sum(x["discharge"] for x in group))
            available=max(0.,cap_kw+sum(q["discharge"] for q in group))
            # Fill shared import headroom in least-slack (most urgent) order.
            for q in sorted(group,key=lambda x:(x["slack"],x["r"].departure_utc,x["sid"])):
                q["charge"]=min(q["charge"],available)
                available-=q["charge"]
            net=sum(q["charge"]-q["discharge"] for q in group)
            excess=max(0.,net-cap_kw)
            if excess>1e-6:
                violation_counts["transformer_intervals"]+=1
                max_overload=max(max_overload,excess)
            transformer_net.append((k,tr,net,cap_kw,excess))

        for q in reqs:
            r=q["r"];sid=q["sid"];ev=q["ev"];h=q["h"]
            pc=float(q["charge"]);pdis=float(q["discharge"])
            if pc>1e-9 and pdis>1e-9: violation_counts["exclusive"]+=1
            if pc>float(r.max_charge_kW)+1e-7 or pdis>float(r.max_discharge_kW)+1e-7: violation_counts["power"]+=1
            gc=pc*h; gd=pdis*h
            bc=gc*float(r.charge_efficiency); bd=gd/max(float(r.discharge_efficiency),1e-12)
            proposed=ev_soc[ev]+(bc-bd)/float(r.battery_capacity_kWh)
            if proposed<float(r.minimum_SOC)-1e-8 or proposed>float(r.maximum_SOC)+1e-8:
                violation_counts["soc"]+=1
                # Reject infeasible command; never clamp state silently.
                pc=pdis=gc=gd=bc=bd=0.
                proposed=ev_soc[ev]
            ev_soc[ev]=proposed
            remaining[sid]=max(0.,remaining[sid]-gc)
            daily_export[ev]+=gd
            if daily_export[ev]>float(r.daily_grid_discharge_limit_kWh)+1e-7: violation_counts["daily_export"]+=1
            rows.append({"date_utc":day,"interval_index":k,"session_id":sid,"ev_id":ev,
                         "transformer_id":q["tr"],"overlap_hours":h,"charge_grid_kW":pc,
                         "discharge_grid_kW":pdis,"charge_grid_kWh":gc,"discharge_grid_kWh":gd,
                         "battery_charge_kWh":bc,"battery_withdrawal_kWh":bd,"soc_after":proposed,
                         "deadline_slack_hours":q["slack"],"state_engine_accepted":True})
        # Count each session departure once at its final active interval.
        interval_end=pd.Timestamp(day,tz="UTC")+pd.Timedelta(minutes=15*(k+1))
        # Departure processing includes assigned requests that lost all effective
        # port overlap; these remain in the denominator and are not silently lost.
        for i,r in s.loc[s[f"ov_{k}"]>0].iterrows():
            sid=str(r.session_id)
            if sid not in departed and pd.Timestamp(r.departure_utc)<=interval_end:
                ev=str(r.synthetic_ev_id);state=ev_soc[ev];target=float(r.departure_SOC_target)
                departures.append({"date_utc":day,"session_id":sid,"ev_id":ev,
                    "achieved_departure_soc":state,"target_soc":target,
                    "shortfall_soc":max(0.,target-state),"served_0p01":state>=target-.01})
                departed.add(sid)

    out=pd.DataFrame(rows); dep=pd.DataFrame(departures); trf=pd.DataFrame(transformer_net,columns=["interval_index","transformer_id","net_ev_kw","fixed_q_headroom_kw","overload_kw"])
    run_time=time.perf_counter()-t0
    return out,dep,trf,{"runtime_seconds":run_time,"assigned_departures":len(dep),
        "departure_satisfaction_rate_assigned":float(dep.served_0p01.mean()) if len(dep) else np.nan,
        "unserved_arrivals":int(unserved_count),"soc_violation_records":violation_counts["soc"],
        "power_violation_records":violation_counts["power"],"simultaneous_records":violation_counts["exclusive"],
        "daily_discharge_limit_violations":violation_counts["daily_export"],
        "fixed_q_transformer_overload_intervals":violation_counts["transformer_intervals"],
        "max_fixed_q_overload_kw":max_overload}
