"""Memory-bounded reconstructed policy comparators for the frozen test split.

This is a new, explicit reconstruction. It does not claim the authors' original
baseline source code and does not load or update the PI-GNN checkpoint.
"""
from __future__ import annotations
import os
import argparse, gc, hashlib, json, math, os, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path((os.environ.get("PIGNN_V2G_ROOT", Path(__file__).resolve().parents[2])))
OUT=ROOT/"30_Final_Experiments"
CACHE=ROOT/"27_Temporal_Training"/"Frozen_Test_Window_Session_Cache"
REF=ROOT/"27_Temporal_Training"/"Reference_Cache"/"split=test"
FLEET=ROOT/"19_EV_Fleet_and_Charging_Infrastructure"/"EV_Fleet_20000.csv"
STATIONS=ROOT/"19_EV_Fleet_and_Charging_Infrastructure"/"Charging_Stations_200.csv"
NET=ROOT/"18_Connected_Electrical_Network"
MAP=ROOT/"19_EV_Fleet_and_Charging_Infrastructure"/"Provisional_Calendar_Mapping.csv"
PRICE=ROOT/"17_Data_Preprocessing_and_Synchronization"/"Processed_CAISO_SP15_Prices_2025.csv"
UNSERVED=ROOT/"27_Temporal_Training"/"Test_Unserved_Arrival_Counts.csv"
DT=.25
METHODS=["B1_UNCONTROLLED","B2_G2V_TOU","B3_RULE_V2G","B4_E_P","B5_CONTRACT_V2G","A6_UNIFORM_DISPATCH"]

def load_inputs(day):
    s=pd.read_csv(CACHE/f"date={day}.csv.gz",low_memory=False)
    s["arrival_utc"]=pd.to_datetime(s.arrival_utc,utc=True);s["departure_utc"]=pd.to_datetime(s.departure_utc,utc=True)
    s=s[(s.arrival_utc<pd.Timestamp(day,tz="UTC")+pd.Timedelta(days=1))&(s.departure_utc>=pd.Timestamp(day,tz="UTC"))].copy()
    s["session_id"]=s.session_id.astype(str);s["synthetic_ev_id"]=s.synthetic_ev_id.astype(str)
    fleet=pd.read_csv(FLEET,usecols=["synthetic_ev_id","battery_capacity_kWh","charge_efficiency","discharge_efficiency","max_charge_kW","max_discharge_kW","minimum_SOC","maximum_SOC","departure_SOC_target","V2G_eligible","daily_grid_discharge_limit_kWh"])
    fleet.synthetic_ev_id=fleet.synthetic_ev_id.astype(str);s=s.merge(fleet,on="synthetic_ev_id",how="left",validate="many_to_one")
    if s.battery_capacity_kWh.isna().any(): raise ValueError("Fleet lookup missing for admitted test sessions")
    start=pd.Timestamp(day,tz="UTC")
    overlap_matrix=np.zeros((len(s),96),dtype=np.float64)
    arr_ns=s.arrival_utc.astype("int64").to_numpy();dep_ns=s.departure_utc.astype("int64").to_numpy()
    for k in range(96):
        a=start+pd.Timedelta(minutes=15*k);b=a+pd.Timedelta(minutes=15)
        # Exact session / interval overlap in UTC, in hours.
        overlap_matrix[:,k]=np.maximum(0,np.minimum(dep_ns,b.value)-np.maximum(arr_ns,a.value))/3.6e12
    s=s.reset_index(drop=True)
    s=pd.concat([s,pd.DataFrame(overlap_matrix,columns=[f"ov_{k}" for k in range(96)])],axis=1)
    # Reconstruct port use within each interval by exact first-come occupancy.
    # If source-assigned sessions overlap on the same port, the earlier arrival
    # occupies it first; a later session can use only the remaining time after
    # that port becomes free. Preserve both the raw availability and effective
    # port-feasible overlap so the resulting service loss is auditable.
    port_arrays=[]
    for k in range(96):
        a=start+pd.Timedelta(minutes=15*k);b=a+pd.Timedelta(minutes=15)
        eff=np.zeros(len(s),dtype=float)
        raw=s[f"ov_{k}"].to_numpy(float)
        # Assign with a positional map (DataFrame indices can be non-contiguous).
        idxpos={ix:i for i,ix in enumerate(s.index)}
        for port,idxs in s.loc[raw>0].groupby("port_id",dropna=False,sort=False).groups.items():
            if pd.isna(port):continue
            rows=s.loc[list(idxs)].sort_values(["arrival_utc","departure_utc","session_id"])
            free=a
            for ix,row in rows.iterrows():
                aa=max(row.arrival_utc,a,free);bb=min(row.departure_utc,b)
                if bb>aa:
                    eff[idxpos[ix]]=(bb-aa).total_seconds()/3600.
                    free=bb
        port_arrays.append(eff)
    s=pd.concat([s.reset_index(drop=True),pd.DataFrame(np.column_stack(port_arrays),columns=[f"portov_{k}" for k in range(96)])],axis=1)
    cal=pd.read_csv(MAP);cal["target_interval_start_utc"]=pd.to_datetime(cal.target_interval_start_utc,utc=True)
    cm=cal[(cal.target_interval_start_utc>=start)&(cal.target_interval_start_utc<start+pd.Timedelta(days=1))].sort_values("target_interval_index_2025_utc")
    if len(cm)!=96 or cm.target_interval_index_2025_utc.duplicated().any(): raise RuntimeError("Incomplete or duplicate target profile map")
    ti=pd.read_csv(NET/"Native_Transformer_Load_Profiles.csv")
    native=ti[ti.interval_index.isin(cm.source_profile_index_2016.astype(int))].copy()
    exp=cm[["target_interval_index_2025_utc","source_profile_index_2016"]].merge(native,left_on="source_profile_index_2016",right_on="interval_index",how="left",validate="many_to_many")
    exp["interval_index"]=(exp.target_interval_index_2025_utc-exp.target_interval_index_2025_utc.min()).astype(int)
    ratings=pd.read_csv(NET/"Selected_Network_Transformers.csv").set_index("id")
    head={};base_loading={}
    for r in exp.itertuples(index=False):
        sr=float(ratings.loc[str(r.transformer_id),"sR"])*1000.
        p=float(r.P_MW)*1000.;q=float(r.Q_Mvar)*1000.
        head[(str(r.transformer_id),int(r.interval_index))]=max(0.,math.sqrt(max(0.,sr*sr-q*q))-p)
        base_loading[(str(r.transformer_id),int(r.interval_index))]=math.sqrt(p*p+q*q)/max(sr,1e-12)
    prices=pd.read_csv(PRICE);prices["interval_start_utc"]=pd.to_datetime(prices.interval_start_utc,utc=True)
    prices=prices.set_index("interval_start_utc").reindex(pd.date_range(start,periods=96,freq="15min"))
    if prices.price_usd_per_kwh.isna().any(): raise ValueError("Missing source-local wholesale price; no interpolation permitted")
    price=prices.price_usd_per_kwh.to_numpy(float)
    station=pd.read_csv(STATIONS).set_index("station_id")
    unserved=pd.read_csv(UNSERVED).set_index("date_utc") if UNSERVED.exists() else pd.DataFrame()
    n_unserved=int(unserved.loc[day,"unserved_arrival_count"]) if day in unserved.index else 0
    return s,head,base_loading,price,station,n_unserved

def prepare_sessions(s):
    # One state trajectory per EV within the window. Starting SOC follows the
    # existing explicit fleet assumption (0.50); no measured SOC is claimed.
    evs=sorted(s.synthetic_ev_id.unique());soc={e:.50 for e in evs};daily={e:0. for e in evs}
    remain={};initial={};target={}
    for r in s.itertuples(index=False):
        e=str(r.synthetic_ev_id);sid=str(r.session_id);cap=float(r.battery_capacity_kWh);eta=float(r.charge_efficiency)
        init=soc[e];initial[sid]=init;target[sid]=float(r.departure_SOC_target)
        need=max(0.,(target[sid]-init)*cap/eta)
        known=float(r.requested_energy_known_to_model) if pd.notna(r.requested_energy_known_to_model) else 0.
        upper=max(0.,(float(r.maximum_SOC)-init)*cap/eta)
        remain[sid]=min(upper,max(need,known))
    return evs,soc,daily,remain,initial,target

def run_method(method,day,s,head,base_loading,price,station,n_unserved,diagnostic=False):
    evs,soc,daily,remain,initial,target=prepare_sessions(s)
    # For B2, use a frozen historical wholesale-price proxy and allocate each
    # session's requested energy into its least-cost overlapping intervals.
    # This is perfect-foresight TOU scheduling, not retail-tariff reproduction.
    tou_plan={}
    if method=="B2_G2V_TOU":
        for r in s.itertuples(index=False):
            sid=str(r.session_id);opts=[]
            for k in range(96):
                h=float(getattr(r,f"portov_{k}"))
                if h>0:opts.append((float(price[k]),k,min(float(r.max_charge_kW)*h,remain[sid])))
            left=remain[sid];selected=set()
            for _,k,cap in sorted(opts):
                if left<=1e-9:break
                selected.add(k);left-=cap
            tou_plan[sid]=selected
    out=[];depart=[];departed_ids=set();overloads=0;max_overload_kw=0.;power_viol=0;soc_viol=0;exclusivity=0;proposal_rows=[]
    price_q25=float(np.quantile(price,.25));price_q75=float(np.quantile(price,.75))
    t0=time.perf_counter()
    for k in range(96):
        raw_active=s.loc[s[f"ov_{k}"]>0]
        active=s.loc[s[f"portov_{k}"]>0].copy()
        if active.empty:
            ended=raw_active[raw_active.departure_utc<=pd.Timestamp(day,tz="UTC")+pd.Timedelta(minutes=15*(k+1))]
            for r in ended.itertuples(index=False):
                sid=str(r.session_id);e=str(r.synthetic_ev_id)
                if sid not in departed_ids:
                    short=max(0.,float(r.departure_SOC_target)-soc[e])
                    depart.append({"date_utc":day,"baseline":method,"session_id":sid,"ev_id":e,"achieved_departure_soc":soc[e],"target_soc":float(r.departure_SOC_target),"shortfall_soc":short,"served_0p01":short<=.01})
                    departed_ids.add(sid)
            continue
        active=active.sort_values(["departure_utc","station_id","session_id"])
        requests=[]
        for r in active.itertuples(index=False):
            sid=str(r.session_id);e=str(r.synthetic_ev_id);h=float(getattr(r,f"portov_{k}"));cap=float(r.battery_capacity_kWh)
            maxsoc=float(r.maximum_SOC);minsoc=float(r.minimum_SOC);eta=float(r.charge_efficiency)
            pchg=min(float(r.max_charge_kW),remain[sid]/max(h,1e-12),(maxsoc-soc[e])*cap/max(eta*h,1e-12))
            pchg=max(0.,pchg)
            eligible=bool(r.V2G_eligible) and bool(r.bidirectional_port_compatible)
            pdis=0.
            tr=str(r.transformer_id);base_head=head.get((tr,k),0.)
            if method in ("B3_RULE_V2G","B4_E_P","B5_CONTRACT_V2G") and eligible:
                # Trigger uses mapped native base apparent loading, not a
                # post-EV loading or AC result. E-P requires both price and stress.
                stress_on=base_loading.get((tr,k),0.)>=.80
                price_on=(method=="B4_E_P" and price[k]>=price_q75)
                discharge_on=(stress_on and (method!="B4_E_P" or price_on))
                if soc[e]>.50 and daily[e]<float(r.daily_grid_discharge_limit_kWh) and discharge_on:
                    pdis=min(float(r.max_discharge_kW),(float(r.daily_grid_discharge_limit_kWh)-daily[e])/max(h,1e-12),
                             (soc[e]-max(minsoc,.50))*cap*float(r.discharge_efficiency)/max(h,1e-12))
                    pdis=max(0.,pdis)
            if method=="B2_G2V_TOU" and k not in tou_plan.get(sid,set()):pchg=0.
            if method in ("B3_RULE_V2G","B4_E_P","B5_CONTRACT_V2G"):
                # Reconstruct TOU shifting while preserving deadline urgency.
                if method in ("B4_E_P","B5_CONTRACT_V2G") and remain[sid]>1e-9 and price[k]>price_q25:
                    until=sum(float(getattr(r,f"ov_{j}")) for j in range(k,96))
                    feasible_charge=min(float(r.max_charge_kW),remain[sid]/max(until,1e-12))
                    pchg=min(pchg,feasible_charge) if until>h+1e-9 else pchg
                if pdis>0:pchg=0.
            if method=="A6_UNIFORM_DISPATCH":
                pchg=min(pchg,remain[sid]/max(h,1e-12))
            requests.append({"r":r,"sid":sid,"ev":e,"tr":str(r.transformer_id),"h":h,"pc":pchg,"pd":pdis})
        if diagnostic:
            for q in requests:
                proposal_rows.append({"date_utc":day,"baseline":method,"interval_index":k,"session_id":q["sid"],"transformer_id":q["tr"],
                    "overlap_hours":q["h"],"proposed_charge_grid_kW_before_transformer_screen":q["pc"],
                    "proposed_discharge_grid_kW_before_transformer_screen":q["pd"],
                    "fixed_Q_import_headroom_kW":head.get((q["tr"],k),0.),
                    "mapped_base_apparent_loading_fraction":base_loading.get((q["tr"],k),0.)})
        # Shared transformer fixed-Q import headroom. Discharging is accepted
        # first; remaining import headroom is allocated deadline-first.
        bytr={}
        for q in requests:bytr.setdefault(q["tr"],[]).append(q)
        accepted=[]
        for tr,rows in bytr.items():
            limit=head.get((tr,k),0.)
            if method=="A6_UNIFORM_DISPATCH":
                remaining=[q for q in rows if q["pc"]>1e-12]
                for q in rows:q["pd"]=0.
                left=max(0.,limit)
                while remaining and left>1e-12:
                    share=left/len(remaining)
                    saturated=[q for q in remaining if q["pc"]<=share+1e-12]
                    if not saturated:
                        for q in remaining:q["pc"]=share
                        left=0.
                    else:
                        for q in saturated:
                            left-=q["pc"]
                            remaining.remove(q)
                accepted.extend(rows)
                continue
            for q in rows:
                pdis=min(q["pd"],max(0.,limit+sum(z["pd"] for z in accepted if z["tr"]==tr)))
                q["pd"]=pdis
                limit+=pdis
            for q in rows:
                pc=min(q["pc"],max(0.,limit));q["pc"]=pc;limit-=pc
            net=sum(q["pc"]-q["pd"] for q in rows)
            ov=max(0.,net-head.get((tr,k),0.))
            if ov>1e-5:overloads+=1;max_overload_kw=max(max_overload_kw,ov)
            accepted.extend(rows)
        for q in requests:
            r=q["r"];sid=q["sid"];e=q["ev"];h=q["h"];pc=q["pc"];pdis=q["pd"]
            if pc>0 and pdis>0:exclusivity+=1
            if pc>float(r.max_charge_kW)+1e-8 or pdis>float(r.max_discharge_kW)+1e-8:power_viol+=1
            egc=pc*h;egd=pdis*h;batc=egc*float(r.charge_efficiency);batd=egd/max(float(r.discharge_efficiency),1e-12)
            soc[e]+=(batc-batd)/float(r.battery_capacity_kWh)
            if soc[e]<float(r.minimum_SOC)-1e-8 or soc[e]>float(r.maximum_SOC)+1e-8:soc_viol+=1
            remain[sid]=max(0.,remain[sid]-egc);daily[e]+=egd
            out.append({"date_utc":day,"baseline":method,"interval_index":k,"session_id":sid,"ev_id":e,"transformer_id":q["tr"],"overlap_hours":h,"charge_grid_kW":pc,"discharge_grid_kW":pdis,"charge_grid_kWh":egc,"discharge_grid_kWh":egd,"battery_charge_kWh":batc,"battery_withdrawal_kWh":batd,"soc_after":soc[e]})
        # session SOC/departure rows after each interval, so a session is counted once.
        ended=raw_active[raw_active.departure_utc<=pd.Timestamp(day,tz="UTC")+pd.Timedelta(minutes=15*(k+1))]
        if not ended.empty:
            for r in ended.itertuples(index=False):
                sid=str(r.session_id);e=str(r.synthetic_ev_id)
                if sid not in departed_ids:
                    short=max(0.,float(r.departure_SOC_target)-soc[e])
                    depart.append({"date_utc":day,"baseline":method,"session_id":sid,"ev_id":e,"achieved_departure_soc":soc[e],"target_soc":float(r.departure_SOC_target),"shortfall_soc":short,"served_0p01":short<=.01})
                    departed_ids.add(sid)
    elapsed=time.perf_counter()-t0
    frame=pd.DataFrame(out);dep=pd.DataFrame(depart)
    if frame.empty: frame=pd.DataFrame(columns=["date_utc","baseline","interval_index","session_id","ev_id","transformer_id","overlap_hours","charge_grid_kW","discharge_grid_kW","charge_grid_kWh","discharge_grid_kWh","battery_charge_kWh","battery_withdrawal_kWh","soc_after"])
    blocked_hours=float((s[[f"ov_{k}" for k in range(96)]].to_numpy(float)-s[[f"portov_{k}" for k in range(96)]].to_numpy(float)).clip(min=0).sum())
    result={"date_utc":day,"baseline":method,"window_status":"COMPLETE","intervals":96,"active_session_interval_records":int(len(frame)),"departures":int(len(dep)),"departure_shortfalls_gt_0p01":int((dep.shortfall_soc>.01).sum()) if len(dep) else 0,"departure_satisfaction_rate":float(dep.served_0p01.mean()) if len(dep) else None,"unserved_arrivals_fixed_admission":n_unserved,"port_blocked_overlap_hours_due_to_assigned_port_conflicts":blocked_hours,"grid_charge_kWh":float(frame.charge_grid_kWh.sum()),"grid_discharge_kWh":float(frame.discharge_grid_kWh.sum()),"SOC_transition_violation_records":soc_viol,"power_violation_records":power_viol,"simultaneous_charge_discharge_records":exclusivity,"fixed_Q_transformer_overload_intervals":overloads,"max_fixed_Q_overload_kW":max_overload_kw,"runtime_seconds":elapsed,"native_AC_verified":False,"economic_claim_status":"NOT_COMPUTED: verified retail/export tariff and terminal-energy matched ledger unavailable","assumption":"per-window initial SOC 0.50; continuous within window; no inter-window driving consumption; existing assigned sessions; assigned-port occupancy serialized by exact UTC first-come rule; 15-min exact-overlap; fixed-Q transformer screen"}
    if diagnostic:return frame,dep,result,pd.DataFrame(proposal_rows)
    return frame,dep,result

def run_day(day):
    config_path=OUT/"Point25_5_Reconstructed_Baseline_Configuration.json"
    if not config_path.exists():raise FileNotFoundError("Frozen baseline config must be written before evaluation")
    conf=json.loads(config_path.read_text(encoding="utf-8"));h=hashlib.sha256(config_path.read_bytes()).hexdigest()
    s,head,base_loading,price,station,n_unserved=load_inputs(day)
    root=OUT/"Reconstructed_Baseline_Results";root.mkdir(exist_ok=True)
    summaries=[]
    for method in METHODS:
        f,d,r=run_method(method,day,s,head,base_loading,price,station,n_unserved);r["baseline_config_sha256"]=h
        # Atomic per-method/window persistence supports resumption and avoids
        # ever counting a partially written output as complete.
        p=root/f"{method}_{day}_Dispatch.csv";tmp=p.with_suffix(".tmp");f.to_csv(tmp,index=False);os.replace(tmp,p)
        p=root/f"{method}_{day}_Departures.csv";tmp=p.with_suffix(".tmp");d.to_csv(tmp,index=False);os.replace(tmp,p)
        p=root/f"{method}_{day}_Summary.json";tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(r,indent=2),encoding="utf-8");os.replace(tmp,p)
        summaries.append(r)
        del f,d
    return summaries

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--date",required=True);a=ap.parse_args()
    res=run_day(str(pd.Timestamp(a.date).date()));print(json.dumps(res,indent=2))

if __name__=="__main__":main()
