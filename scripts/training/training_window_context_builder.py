"""Date-generalized, training-only context and independent no-V2G reference cache.

All calendar and SOC policies remain provisional. This module reads only windows
whose graph manifest split is train and candidate_usable_window is true. It uses
the existing SimBench calendar mapping and makes a logged runtime correction only
when that mapping points a requested wall-clock slot at a nonexistent native slot.
"""
from __future__ import annotations
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import hashlib, json, math, os, time, sys
import numpy as np
import pandas as pd

ROOT=Path((os.environ.get("PIGNN_V2G_ROOT", Path(__file__).resolve().parents[2])))
OUT=ROOT/"27_Temporal_Training"
GRAPH=ROOT/"20_Dynamic_Heterogeneous_Graph"
FLEETDIR=ROOT/"19_EV_Fleet_and_Charging_Infrastructure"
NETDIR=ROOT/"18_Connected_Electrical_Network"
SIMDIR=ROOT/"17_Data_Preprocessing_and_Synchronization"/"Processed_SimBench_Scenario0"
PREP=ROOT/"17_Data_Preprocessing_and_Synchronization"
BASE=ROOT/"26A_Critical_Blocker_Resolution"
DT_H=.25
SESSION_SCHEMA="training-window-session-cache-v1"
REFERENCE_POLICY="independent_deadline_priority_charge_only_qh_headroom_v2"
sys.path.insert(0,str(ROOT/"25A_Equation_Verification_and_Model_Integration"))
sys.path.insert(0,str(ROOT/"25B_Dynamic_EV_State_Engine"))
sys.path.insert(0,str(ROOT/"26_Master_Research_Completion"/"22F_Algorithm_Integration"))

def sha256(path:Path,block=8*1024*1024):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        while b:=f.read(block):h.update(b)
    return h.hexdigest()

def _file_id(p:Path):
    s=p.stat();return {"path":str(p),"size":s.st_size,"mtime_ns":s.st_mtime_ns}

def _bool(s):
    if s.dtype==bool:return s
    return s.astype(str).str.strip().str.lower().isin(["true","1","yes"])

def permitted_training_dates():
    m=pd.read_csv(GRAPH/"Graph_Window_Manifest.csv")
    q=m[(m.split=="train") & _bool(m.candidate_usable_window)].copy()
    if q.date_utc.duplicated().any():raise ValueError("Duplicate usable training dates in graph manifest")
    return q.sort_values("date_utc").date_utc.astype(str).tolist()

def permitted_validation_dates():
    m=pd.read_csv(GRAPH/"Graph_Window_Manifest.csv")
    q=m[(m.split=="validation")&_bool(m.candidate_usable_window)].copy()
    return q.sort_values("date_utc").date_utc.astype(str).tolist()

def permitted_test_dates():
    m=pd.read_csv(GRAPH/"Graph_Window_Manifest.csv")
    q=m[(m.split=="test")&_bool(m.candidate_usable_window)].copy()
    if q.date_utc.duplicated().any():raise ValueError("Duplicate usable frozen-test dates")
    return q.sort_values("date_utc").date_utc.astype(str).tolist()

def _session_cache_root(split="train"):
    return OUT/{"train":"Training_Window_Session_Cache","validation":"Validation_Window_Session_Cache","test":"Frozen_Test_Window_Session_Cache"}[split]

def _unserved_arrival_count_by_date(split="train"):
    src=FLEETDIR/"Unserved_and_Queued_Sessions.csv"; dest=OUT/f"{split.title()}_Unserved_Arrival_Counts.csv"
    ident=_file_id(src)
    if dest.exists() and Path(str(dest)+".json").exists():
        old=pd.read_csv(dest)
        if json.loads(Path(str(dest)+".json").read_text()).get("identity")==ident:
            return dict(zip(old.date_utc.astype(str),old.unserved_arrival_count.astype(int)))
    counts={};rows=0
    for c in pd.read_csv(src,usecols=["arrival_utc","assigned","target_data_split"],chunksize=120_000,low_memory=False):
        rows+=len(c);take=(c.target_data_split.astype(str)==split)&~_bool(c.assigned)
        if not take.any():continue
        d=pd.to_datetime(c.loc[take,"arrival_utc"],utc=True,errors="coerce").dt.strftime("%Y-%m-%d")
        for day,n in d.value_counts(dropna=True).items():counts[day]=counts.get(day,0)+int(n)
    pd.DataFrame([{"date_utc":d,"unserved_arrival_count":n} for d,n in sorted(counts.items())]).to_csv(dest,index=False)
    Path(str(dest)+".json").write_text(json.dumps({"identity":ident,"rows_scanned":rows,"rule":f"unassigned {split}-split arrival requests counted by original UTC arrival date","other_split_rows_used":False,"test_rows_used":False},indent=2),encoding="utf-8")
    return counts

def ensure_training_session_cache(force=False,chunksize=160_000,split="train"):
    """Index one permitted split's assigned sessions into per-day gzip files."""
    if split not in {"train","validation","test"}:raise PermissionError("Unknown context split")
    root=_session_cache_root(split); root.mkdir(parents=True,exist_ok=True)
    src=FLEETDIR/"Synthetic_EV_Sessions_2025.csv"; marker=root/"CACHE_MANIFEST.json"
    dates={"train":permitted_training_dates,"validation":permitted_validation_dates,"test":permitted_test_dates}[split](); date_set=set(dates)
    ident={"schema":SESSION_SCHEMA,"split":split,"source":_file_id(src),"window_dates_sha256":hashlib.sha256("\n".join(dates).encode()).hexdigest()}
    if not force and marker.exists():
        old=json.loads(marker.read_text(encoding="utf-8"))
        if old.get("identity")==ident and all((root/f"date={d}.csv.gz").exists() for d in dates):return old
    # Delete only generated session-cache products after verifying their directory.
    for p in root.glob("date=*.csv.gz"):p.unlink()
    cols=["session_id","synthetic_ev_id","arrival_utc","departure_utc","assigned","target_data_split","crosses_target_split_boundary","requested_energy_known_to_model","SOC_target_battery_energy_requirement_kWh","initial_SOC_assumption","departure_SOC_target_assumption","station_id","port_id","transformer_id","feeder_id","EV_cluster_id","bidirectional_port_compatible"]
    counts={d:0 for d in dates}; t0=time.perf_counter(); max_span=0; source_rows=0
    # Training split is selected before extracting any session fields for the cache.
    for chunk in pd.read_csv(src,usecols=cols,chunksize=chunksize,low_memory=False):
        source_rows+=len(chunk)
        keep=(chunk.target_data_split.astype(str)==split)&_bool(chunk.assigned)&~_bool(chunk.crosses_target_split_boundary)
        if not keep.any():continue
        c=chunk.loc[keep].copy()
        a=pd.to_datetime(c.arrival_utc,utc=True,errors="coerce");b=pd.to_datetime(c.departure_utc,utc=True,errors="coerce")
        valid=a.notna()&b.notna()&b.gt(a)
        c=c.loc[valid].copy();a=a[valid];b=b[valid]
        start_day=a.dt.floor("D");end_day=(b-pd.Timedelta(nanoseconds=1)).dt.floor("D")
        span=(end_day-start_day).dt.days
        # Historical ACN-derived requests can span multiple days. Expand only
        # across dates that are actually permitted training windows; never emit
        # validation/test dates and never truncate overlap at a day boundary.
        if (span>366).any():raise RuntimeError("Session exceeds one-year integrity guard; quarantine for source review")
        max_span=max(max_span,int(span.max()) if len(span) else 0)
        c["arrival_utc"]=a.astype(str);c["departure_utc"]=b.astype(str)
        c["_arrival_day"]=start_day.dt.strftime("%Y-%m-%d");c["_end_day"]=end_day.dt.strftime("%Y-%m-%d");c["_span"]=span.to_numpy()
        for off in range(0,max(1,int(span.max())+1 if len(span) else 1)):
            take=c["_span"].ge(off)
            if not take.any():continue
            target=(pd.to_datetime(c.loc[take,"_arrival_day"])+pd.to_timedelta(off,unit="D")).dt.strftime("%Y-%m-%d")
            sub=c.loc[take].copy();sub["_cache_day"]=target.to_numpy()
            sub=sub[sub._cache_day.isin(date_set)]
            if sub.empty:continue
            for d,g in sub.groupby("_cache_day",sort=False):
                out=root/f"date={d}.csv.gz";write=g.drop(columns=["_arrival_day","_end_day","_span","_cache_day"])
                write.to_csv(out,index=False,mode="a" if out.exists() else "w",header=not out.exists(),compression="gzip")
                counts[str(d)]+=len(write)
    result={"identity":ident,"source_rows_scanned":source_rows,"split":split,"window_count":len(dates),"rows_by_window":counts,"max_session_calendar_span_days":max_span,"created_unix":time.time(),"build_seconds":time.perf_counter()-t0,"excluded_splits_used":False,"source_sha256":sha256(src)}
    marker.write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result

@lru_cache(maxsize=1)
def _calendar_mapping_table():
    allmap=pd.read_csv(FLEETDIR/"Provisional_Calendar_Mapping.csv")
    allmap["target_interval_start_utc"]=pd.to_datetime(allmap.target_interval_start_utc,utc=True)
    return allmap


def _source_profile_map(day):
    allmap=_calendar_mapping_table()
    start=pd.Timestamp(day,tz="UTC");end=start+pd.Timedelta(days=1)
    m=allmap[(allmap.target_interval_start_utc>=start)&(allmap.target_interval_start_utc<end)].sort_values("target_interval_index_2025_utc").copy()
    if len(m)!=96 or m.source_profile_index_2016.isna().any():raise RuntimeError(f"Provisional calendar mapping incomplete for {day}")
    if m.target_interval_index_2025_utc.duplicated().any():
        raise ValueError(f"Non-unique target interval in calendar map for {day}")
    # Validate the selected row against the actual native profile timestamp.
    # Point 17's fallback used slot 95 when a mapped 2016 DST-transition date
    # lacked a requested wall-clock slot. That silently mapped the missing hour
    # to 23:45. Keep the source calendar policy, but substitute the nearest
    # same-season, same-weekday native date that actually contains that slot.
    times,slot_lookup=_simbench_time_index()
    m["source_profile_index_original_2016"]=m.source_profile_index_2016.astype(int)
    corrected=[];reasons=[]
    season_months={12:(12,1,2),1:(12,1,2),2:(12,1,2),3:(3,4,5),4:(3,4,5),5:(3,4,5),
                   6:(6,7,8),7:(6,7,8),8:(6,7,8),9:(9,10,11),10:(9,10,11),11:(9,10,11)}
    source_dates=sorted({d for d,_ in slot_lookup})
    for row in m.itertuples(index=False):
        src_date=pd.Timestamp(row.source_simbench_date_2016).date()
        slot=int(row.source_quarter_hour_slot)
        ix=int(row.source_profile_index_2016)
        expected=pd.Timestamp(src_date)+pd.Timedelta(minutes=15*slot)
        actual=pd.Timestamp(times[ix])
        reason=""
        if actual != expected:
            target_date=pd.Timestamp(row.target_local_date).date()
            months=season_months[target_date.month]
            candidates=[d for d in source_dates if d.weekday()==target_date.weekday() and d.month in months and (d,slot) in slot_lookup]
            if not candidates:
                raise ValueError(f"No native SimBench date supports mapped weekday/season/slot for target {row.target_interval_start_utc}, expected {expected}")
            replacement=min(candidates,key=lambda d:(abs(pd.Timestamp(d).dayofyear-pd.Timestamp(target_date).dayofyear),d))
            ix=int(slot_lookup[(replacement,slot)])
            actual=pd.Timestamp(times[ix])
            if actual != pd.Timestamp(replacement)+pd.Timedelta(minutes=15*slot):
                raise ValueError(f"Corrected source profile timestamp mismatch for target {row.target_interval_start_utc}")
            reason=(f"Mapped source date {src_date} lacks local quarter-hour slot {slot}; replaced fallback profile index "
                    f"{int(row.source_profile_index_2016)} with nearest same-season, same-weekday date {replacement} profile index {ix}")
            corrected.append((replacement.isoformat(),ix));reasons.append(reason)
        else:
            corrected.append((src_date.isoformat(),ix));reasons.append("")
    m["source_simbench_date_2016"]=[x[0] for x in corrected]
    m["source_profile_index_2016"]=[x[1] for x in corrected]
    m["calendar_mapping_correction_reason"]=reasons
    m["source_date_slot_index_mismatch"]=np.asarray([bool(x) for x in reasons],dtype=bool)
    return m.reset_index(drop=True)


@lru_cache(maxsize=1)
def _simbench_time_index():
    t=pd.read_csv(SIMDIR/"LoadProfile.csv",sep=";",usecols=["time"])
    times=pd.to_datetime(t.time,format="%d.%m.%Y %H:%M")
    slot_lookup={}
    # Repeated local wall slots at the native autumn DST transition retain the
    # existing deterministic last-row convention; missing spring slots remain
    # absent and are handled by the neighboring-date rule above.
    for i,ts in enumerate(times):slot_lookup[(ts.date(),ts.hour*4+ts.minute//15)]=i
    return times,slot_lookup

def _load_split_dynamic_edges(date_utc,split):
    """Read only the requested manifest-approved split relation partition."""
    root=GRAPH;date=pd.Timestamp(date_utc,tz="UTC");start=date;end=start+pd.Timedelta(days=1)
    manifest=pd.read_csv(root/"Graph_Window_Manifest.csv");q=manifest[manifest.date_utc.astype(str).eq(date.strftime("%Y-%m-%d"))]
    if len(q)!=1 or str(q.iloc[0].split)!=split or not bool(q.iloc[0].candidate_usable_window):raise PermissionError(f"Not a usable {split} graph window")
    p=root/"Dynamic_Edge_Attributes"/"year=2025"/f"part-{split}.csv.gz";pieces=[]
    for chunk in pd.read_csv(p,chunksize=100_000):
        a=pd.to_datetime(chunk.activation_start_utc,utc=True);b=pd.to_datetime(chunk.activation_end_utc_exclusive,utc=True)
        take=(a<end)&(b>start)&chunk.eligible_for_window_graph.astype(bool)&~chunk.template_quarantined.astype(bool)&~chunk.cross_partition_session.astype(bool)
        if take.any():pieces.append(chunk.loc[take].copy())
    if not pieces:return {"edge_index":np.empty((2,0),dtype=np.int64),"active":np.zeros((96,0),bool),"overlap_hours":np.zeros((96,0),np.float32),"records":0}
    df=pd.concat(pieces,ignore_index=True).drop_duplicates(["session_id","EV_cluster_id","station_id"])
    pairs=df[["EV_cluster_id","station_id"]].drop_duplicates().reset_index(drop=True);pair_idx={(r.EV_cluster_id,r.station_id):i for i,r in pairs.iterrows()}
    node=pd.read_csv(root/"Heterogeneous_Graph_Node_Inventory.csv");local={}
    for typ,g in node.groupby("node_type",sort=True):local.update({r.node_id:(str(typ),i) for i,r in enumerate(g.sort_values("node_index").itertuples())})
    active=np.zeros((96,len(pairs)),bool);overlap=np.zeros((96,len(pairs)),np.float32)
    for r in df.itertuples():
        aa=max(pd.Timestamp(r.activation_start_utc),start);bb=min(pd.Timestamp(r.activation_end_utc_exclusive),end)
        for t in range(96):
            lo=start+pd.Timedelta(minutes=15*t);hi=lo+pd.Timedelta(minutes=15);sec=max(0,(min(bb,hi)-max(aa,lo)).total_seconds())
            if sec:j=pair_idx[(r.EV_cluster_id,r.station_id)];active[t,j]=True;overlap[t,j]+=sec/3600
    ev=np.array([local[r.EV_cluster_id][1] for r in pairs.itertuples()]);st=np.array([local[r.station_id][1] for r in pairs.itertuples()])
    return {"edge_index":np.stack([ev,st]),"active":active,"overlap_hours":overlap,"records":len(df)}

@dataclass
class TrainingWindowContext:
    date_utc:str
    manifest:dict
    graph_window:object
    dynamic_edges:dict
    sessions:pd.DataFrame
    interval_sessions:list[pd.DataFrame]
    calendar_map:pd.DataFrame
    transformer_profiles:pd.DataFrame
    load_profiles:pd.DataFrame
    renewable_profiles:pd.DataFrame
    network_inputs:pd.DataFrame
    price:pd.DataFrame
    carbon:pd.DataFrame
    reference_dir:Path
    reference_dispatch:pd.DataFrame
    unserved_arrival_count:int
    provenance:dict

def _aggregate_network_inputs(load_profiles,renewable_profiles,calendar_map):
    """Map native equipment profile factors to MW/Mvar using selected equipment ratings."""
    loads=pd.read_csv(NETDIR/"Selected_Network_Loads.csv",usecols=["id","profile","pLoad_MW","qLoad_Mvar"])
    gens=pd.read_csv(NETDIR/"Selected_Network_Generators.csv",usecols=["id","profile","generator_class","pRES","qRES"])
    lp=load_profiles.reset_index(drop=True);rp=renewable_profiles.reset_index(drop=True)
    rows=[]
    for k in range(96):
        p=q=gres=0.0;missing=[]
        for r in loads.itertuples(index=False):
            colp=f"{r.profile}_pload";colq=f"{r.profile}_qload"
            if colp not in lp or colq not in lp: missing.append(f"load:{r.profile}");continue
            # SimBench load profiles are per-unit multipliers; selected equipment
            # ratings are MW/Mvar. This is the native-profile reconstruction used
            # by the existing network conversion and is not measured CA demand.
            p+=float(r.pLoad_MW)*float(lp.at[k,colp]);q+=float(r.qLoad_Mvar)*float(lp.at[k,colq])
        for r in gens.itertuples(index=False):
            if str(r.generator_class).lower()!="renewable": continue
            if r.profile not in rp: missing.append(f"renewable:{r.profile}");continue
            gres+=float(r.pRES)*float(rp.at[k,r.profile])
        if missing: raise RuntimeError("Profile columns missing for native equipment: "+", ".join(sorted(set(missing))[:8]))
        rows.append({"interval_index":k,"timestamp_utc":calendar_map.iloc[k].target_interval_start_utc,
          "source_profile_index_2016":int(calendar_map.iloc[k].source_profile_index_2016),
          "native_non_ev_demand_MW":p,"native_non_ev_reactive_demand_Mvar":q,
          "renewable_available_MW":gres,"renewable_quantity_provenance":"selected native generator pRES multiplied by mapped SimBench RESProfile factor"})
    return pd.DataFrame(rows)

def _build_reference(ctx:TrainingWindowContext,force=False,initial_state=None):
    """Causal independent no-V2G reference; only accepted state-engine energy is cached."""
    cache=ctx.reference_dir;cache.mkdir(parents=True,exist_ok=True)
    files={"dispatch":cache/"Corrected_NoV2G_Reference_Dispatch.csv","summary":cache/"Reference_Summary.json","checkpoint":cache/"Reference_Checkpoint.json"}
    init_hash=hashlib.sha256(json.dumps(initial_state or {},sort_keys=True).encode()).hexdigest()
    hdata={"policy":REFERENCE_POLICY,"date":ctx.date_utc,"sessions_sha256":hashlib.sha256(ctx.sessions.to_csv(index=False).encode()).hexdigest(),"initial_state_hash":init_hash,
      "calendar_map_sha256":hashlib.sha256(ctx.calendar_map[["target_interval_index_2025_utc","source_profile_index_2016"]].to_csv(index=False).encode()).hexdigest(),
      "fleet":_file_id(FLEETDIR/"EV_Fleet_20000.csv"),"station_inventory":_file_id(FLEETDIR/"Charging_Stations_200.csv"),
      "transformers":_file_id(NETDIR/"Selected_Network_Transformers.csv"),"transformer_profiles":hashlib.sha256(ctx.transformer_profiles.to_csv(index=False).encode()).hexdigest()}
    config_hash=hashlib.sha256(json.dumps(hdata,sort_keys=True).encode()).hexdigest()
    if not force and files["summary"].exists() and files["dispatch"].exists() and files["checkpoint"].exists():
        old=json.loads(files["summary"].read_text(encoding="utf-8"))
        if old.get("config_hash")==config_hash:
            d=pd.read_csv(files["dispatch"]);return d
    from pignn_state.state_engine import EVStateEngine
    from sparse_bidirectional_projection import ProjectionInput,solve_sparse_projection
    fleet=pd.read_csv(FLEETDIR/"EV_Fleet_20000.csv",low_memory=False);fleet.synthetic_ev_id=fleet.synthetic_ev_id.astype(str);fi=fleet.set_index("synthetic_ev_id")
    eids=sorted(ctx.sessions.synthetic_ev_id.astype(str).unique());eng=EVStateEngine(fleet[fleet.synthetic_ev_id.isin(eids)].to_dict("records"))
    if initial_state:
        for e,z in initial_state.items():
            if e in eng.states: eng.states[e].soc=float(z["soc"]);eng.states[e].daily_discharge_grid_kwh=float(z.get("daily_discharge_grid_kwh",0.));eng.states[e].daily_reset_utc_date=ctx.date_utc
    tfs=pd.read_csv(NETDIR/"Selected_Network_Transformers.csv").set_index("id")
    stmap=pd.read_csv(FLEETDIR/"Station_Bus_Transformer_Mapping.csv").set_index("station_id")
    station_inventory=pd.read_csv(FLEETDIR/"Charging_Stations_200.csv").set_index("station_id")
    tr=ctx.transformer_profiles.set_index([ctx.transformer_profiles.transformer_id.astype(str),ctx.transformer_profiles.target_interval_index.astype(int)])
    pieces=cache/"interval_parts";pieces.mkdir(exist_ok=True)
    disp=[];summ=[];delivered_by_session={};day_start=pd.Timestamp(ctx.date_utc,tz="UTC");start_k=0
    if not force and files["checkpoint"].exists():
        oldcp=json.loads(files["checkpoint"].read_text(encoding="utf-8"))
        if oldcp.get("config_hash")==config_hash and int(oldcp.get("next_interval",0))>0:
            start_k=int(oldcp["next_interval"])
            for e,z in oldcp.get("reference_engine_SOC",{}).items():
                if e in eng.states:eng.states[e].soc=float(z["soc"] if isinstance(z,dict) else z)
            delivered_by_session={str(e):float(v) for e,v in oldcp.get("delivered_by_session_kWh",{}).items()}
            for pp in sorted(pieces.glob("interval=*.csv")):disp.extend(pd.read_csv(pp).to_dict("records"))
    if force:
        for pp in pieces.glob("interval=*.csv"):pp.unlink()
        if files["dispatch"].exists():files["dispatch"].unlink()
        if files["checkpoint"].exists():files["checkpoint"].unlink()
        if files["summary"].exists():files["summary"].unlink()
        start_k=0;disp=[]
    for k in range(start_k,96):
        active=ctx.interval_sessions[k].copy()
        if active.empty:
            eng.step((day_start+pd.Timedelta(minutes=15*k)).to_pydatetime(),DT_H,[],{})
            summ.append({"interval_index":k,"active_sessions":0,"accepted_charge_kWh":0.,"state_rejections":0,"status":"NO_CONNECTED_EV_SKIP"})
            part=pieces/f"interval={k:03d}.csv";pd.DataFrame(columns=["interval_index","timestamp_utc","ev_id","session_id","station_id","port_id","transformer_id","EV_cluster_id","overlap_hours","grid_charge_kWh","grid_charge_kW","grid_discharge_kWh","reference_solver_status","accepted"]).to_csv(part,index=False)
            oldcp={"config_hash":config_hash,"date":ctx.date_utc,"completed_interval":k,"next_interval":k+1,"reference_engine_SOC":{e:{"soc":s.soc,"daily_discharge_grid_kwh":s.daily_discharge_grid_kwh} for e,s in eng.states.items()},"training_only":True}
            files["checkpoint"].write_text(json.dumps(oldcp,indent=2),encoding="utf-8");continue
        active=active.sort_values(["station_id","session_id"]).reset_index(drop=True)
        if active.synthetic_ev_id.duplicated().any():raise RuntimeError(f"Overlapping EV sessions for same EV at {ctx.date_utc} interval {k}")
        # Confirm exact port collisions by UTC overlap; sub-interval sequential use is valid.
        for port,g in active.dropna(subset=["port_id"]).groupby("port_id"):
            q=g.assign(_a=pd.to_datetime(g.arrival_utc,utc=True),_b=pd.to_datetime(g.departure_utc,utc=True)).sort_values("_a")
            if len(q)>1 and bool((q._a.iloc[1:].reset_index(drop=True)<q._b.iloc[:-1].reset_index(drop=True)).any()):raise RuntimeError(f"True port collision {port} in {ctx.date_utc} interval {k}")
        tids=sorted(active.transformer_id.astype(str).unique());limits={}
        for tid in tids:
            z=tr.loc[(tid,k)];rating=float(tfs.loc[tid].sR)*1000.;p=float(z.P_MW)*1000.;q=float(z.Q_Mvar)*1000.
            limits[tid]=max(0.,math.sqrt(max(0.,rating*rating-q*q))-p)*DT_H
        ev=active.synthetic_ev_id.astype(str).tolist();ov=active.overlap_hours.astype(float).to_numpy();n=len(active)
        pmax=[];targets=[]
        for i,r in enumerate(active.itertuples()):
            f=fi.loc[ev[i]];st=eng.states[ev[i]];target=float(f.departure_SOC_target)
            req_soc=max(0.,(target-st.soc)*st.capacity_kwh/float(f.charge_efficiency))
            known=max(0.,float(r.requested_energy_known_to_model) if pd.notna(r.requested_energy_known_to_model) else 0.)
            known=max(0.,known-delivered_by_session.get(str(r.session_id),0.))
            upper=max(0.,(float(f.maximum_SOC)-st.soc)*st.capacity_kwh/float(f.charge_efficiency))
            # Reference policy honors both the departure target and request, bounded by SOC headroom.
            req=min(upper,max(req_soc,known))
            pmax.append(min(float(f.max_charge_kW),req/max(float(ov[i]),1e-9)));targets.append(target)
        # Exact UTC event sweep validates real station concurrency. The sparse
        # projection API treats every request as connected for the full interval,
        # which overcounts sequential sub-interval sessions; give its internal
        # port guard one virtual port per request only after the exact sweep.
        # Transformer limits remain shared, conservatively, over the interval.
        for station,g in active.groupby("station_id",sort=False):
            events=[]
            for r in g.itertuples():
                aa=max(pd.Timestamp(r.arrival_utc),day_start+pd.Timedelta(minutes=15*k));bb=min(pd.Timestamp(r.departure_utc),day_start+pd.Timedelta(minutes=15*(k+1)))
                events.extend([(aa,1),(bb,-1)])
            occupancy=0;peak=0
            for _,delta in sorted(events,key=lambda z:(z[0],z[1])): occupancy+=delta;peak=max(peak,occupancy)
            if peak>int(station_inventory.loc[str(station),"ports"]):raise RuntimeError(f"Exact station-port occupancy exceeds installed ports: {station} peak={peak}")
        # Deterministic deadline-priority reference, independent of model logits.
        # The limits below are quarter-hour energy headroom from native fixed-Q
        # transformer screening; exact connector concurrency was checked above.
        station_remaining={str(s):int(station_inventory.loc[str(s),"ports"])*72.0*DT_H for s in active.station_id.unique()}
        alloc=np.zeros(n,dtype=float);order=sorted(range(n),key=lambda i:(pd.Timestamp(active.iloc[i].departure_utc),str(active.iloc[i].session_id)))
        for i in order:
            tid=str(active.iloc[i].transformer_id);sid=str(active.iloc[i].station_id);hours=max(float(ov[i]),1e-12)
            p=min(float(pmax[i]),limits[tid]/hours,station_remaining[sid]/hours)
            p=max(0.,p);alloc[i]=p;energy=p*hours
            limits[tid]=max(0.,limits[tid]-energy);station_remaining[sid]=max(0.,station_remaining[sid]-energy)
        sol={"p_charge_kw":alloc.reshape(n,1),"status":"DETERMINISTIC_DEADLINE_PRIORITY_FIXED_Q_AVERAGE_HEADROOM"}
        start=day_start+pd.Timedelta(minutes=15*k); dispatch={};rows=[]
        for i,r in enumerate(active.to_dict("records")):
            sid=str(r["session_id"]);e=str(r["synthetic_ev_id"]);pc=float(sol["p_charge_kw"][i,0]);dispatch[sid]={"p_charge_grid_kw":pc,"p_discharge_grid_kw":0.}
            rows.append({"synthetic_ev_id":e,"session_id":sid,"arrival_utc":r["arrival_utc"],"departure_utc":r["departure_utc"],"assigned":True,"bidirectional_port_compatible":bool(r["bidirectional_port_compatible"])})
        actual=eng.step(start.to_pydatetime(),DT_H,rows,dispatch)
        reject=[x for x in actual if not x["accepted"]]
        if reject:raise RuntimeError(f"Reference engine rejected {len(reject)} LP commands; first={reject[0]['rejection_reason']}")
        energies={x["session_id"]:x["grid_charge_energy_kwh"] for x in actual}
        for sid,energy in energies.items():delivered_by_session[sid]=delivered_by_session.get(sid,0.)+float(energy)
        for i,r in enumerate(active.to_dict("records")):
            sid=str(r["session_id"]);disp.append({"interval_index":k,"timestamp_utc":start.isoformat(),"ev_id":str(r["synthetic_ev_id"]),"session_id":sid,"station_id":str(r["station_id"]),"port_id":r.get("port_id"),"transformer_id":str(r["transformer_id"]),"EV_cluster_id":str(r["EV_cluster_id"]),"overlap_hours":float(r["overlap_hours"]),"grid_charge_kWh":float(energies[sid]),"grid_charge_kW":float(sol["p_charge_kw"][i,0]),"grid_discharge_kWh":0.,"reference_solver_status":sol["status"],"accepted":True})
        summ.append({"interval_index":k,"active_sessions":n,"accepted_charge_kWh":float(sum(energies.values())),"state_rejections":0,"status":sol["status"]})
        # Atomic interval checkpoint and append-only cache makes interrupted generation resumable.
        part=pieces/f"interval={k:03d}.csv";tmp=part.with_suffix(".tmp");pd.DataFrame(disp[-len(active):]).to_csv(tmp,index=False);os.replace(tmp,part)
        ck={"config_hash":config_hash,"date":ctx.date_utc,"completed_interval":k,"next_interval":k+1,"reference_engine_SOC":{e:{"soc":s.soc,"daily_discharge_grid_kwh":s.daily_discharge_grid_kwh} for e,s in eng.states.items()},"delivered_by_session_kWh":delivered_by_session,"training_only":True}
        files["checkpoint"].write_text(json.dumps(ck,indent=2),encoding="utf-8")
    # Materialize the immutable cache only after all 96 interval checkpoints exist.
    parts=[pd.read_csv(p) for p in sorted(pieces.glob("interval=*.csv"))]
    if len(parts)!=96:raise RuntimeError(f"Reference cache incomplete for {ctx.date_utc}: {len(parts)}/96 intervals")
    ref=pd.concat(parts,ignore_index=True) if parts else pd.DataFrame()
    tmp=files["dispatch"].with_suffix(".tmp");ref.to_csv(tmp,index=False);os.replace(tmp,files["dispatch"])
    summary={"date":ctx.date_utc,"config_hash":config_hash,"policy":REFERENCE_POLICY,"intervals":96,"active_session_interval_rows":len(ref),"accepted_rows":int(ref.accepted.sum()) if len(ref) else 0,"charge_grid_kWh":float(ref.grid_charge_kWh.sum()) if len(ref) else 0.,"discharge_kWh":0.,"state_rejections":0,"initial_SOC_policy":"provisional per-EV initial assumption; continuous within each reference window; no measured SOC","terminal_SOC_by_EV":{e:s.soc for e,s in eng.states.items()},"test_data_accessed":False,"calendar_mapping":"existing provisional seasonal+weekday mapping; approval pending"}
    files["summary"].write_text(json.dumps(summary,indent=2),encoding="utf-8")
    return ref

def build_training_window_context(date_utc,generate_reference=True,force_reference=False,session_cache=True,split="train"):
    if split not in {"train","validation","test"}:raise PermissionError("Unknown graph split")
    day=str(pd.Timestamp(date_utc).date()); manifest=pd.read_csv(GRAPH/"Graph_Window_Manifest.csv")
    q=manifest[(manifest.date_utc.astype(str)==day)&(manifest.split==split)&_bool(manifest.candidate_usable_window)]
    if len(q)!=1:raise PermissionError(f"{day} is not one unique usable {split} window")
    mr=q.iloc[0].to_dict()
    if int(mr["interval_count"])!=96 or not _bool(pd.Series([mr["canonical_index_complete"]])).iloc[0]:raise RuntimeError(f"Window {day} is not a complete canonical day")
    cache_manifest=ensure_training_session_cache(split=split) if session_cache else None
    scache=_session_cache_root(split)/f"date={day}.csv.gz"
    if scache.exists():sessions=pd.read_csv(scache,low_memory=False)
    else:sessions=pd.DataFrame(columns=["session_id","synthetic_ev_id","arrival_utc","departure_utc","station_id","port_id","transformer_id","feeder_id","EV_cluster_id","bidirectional_port_compatible","requested_energy_known_to_model"])
    day_start=pd.Timestamp(day,tz="UTC");day_end=day_start+pd.Timedelta(days=1)
    sessions["arrival_utc"]=pd.to_datetime(sessions.arrival_utc,utc=True,errors="coerce");sessions["departure_utc"]=pd.to_datetime(sessions.departure_utc,utc=True,errors="coerce")
    sessions=sessions[(sessions.arrival_utc<day_end)&(sessions.departure_utc>day_start)].copy()
    intervals=[]
    for k in range(96):
        a=day_start+pd.Timedelta(minutes=15*k);b=a+pd.Timedelta(minutes=15)
        z=sessions[(sessions.arrival_utc<b)&(sessions.departure_utc>a)].copy()
        z["overlap_hours"]=(np.minimum(z.departure_utc.astype("int64"),b.value)-np.maximum(z.arrival_utc.astype("int64"),a.value)).clip(lower=0)/3.6e12
        z=z[z.overlap_hours>0]
        intervals.append(z.reset_index(drop=True))
    sessions_hash=hashlib.sha256(sessions.to_csv(index=False).encode()).hexdigest()
    cmap=_source_profile_map(day)
    idx=cmap.source_profile_index_2016.astype(int).to_numpy()
    trafo=pd.read_csv(NETDIR/"Native_Transformer_Load_Profiles.csv")
    native=trafo[trafo.interval_index.isin(idx)].copy()
    if native.duplicated(["interval_index","transformer_id"]).any():
        raise ValueError("Native transformer profile has duplicate (source interval, transformer) physical keys")
    target_map=cmap[["target_interval_index_2025_utc","source_profile_index_2016"]].copy()
    if target_map.target_interval_index_2025_utc.duplicated().any():
        raise ValueError(f"Target calendar mapping is not unique for {day}")
    transformers=native[["transformer_id"]].drop_duplicates().sort_values("transformer_id")
    expanded=target_map.merge(transformers,how="cross",validate="many_to_many")
    # This is a many-target-to-one-physical-row lookup at the complete key
    # (source profile index, transformer). Repeated source intervals across
    # target time are allowed, but physical rows must be unique at that key.
    trafo=expanded.merge(native,left_on=["source_profile_index_2016","transformer_id"],
        right_on=["interval_index","transformer_id"],how="left",validate="many_to_one",suffixes=("","_native"))
    if trafo.P_MW.isna().any() or trafo.Q_Mvar.isna().any() or len(trafo)!=len(cmap)*len(transformers):
        raise RuntimeError(f"Incomplete transformer calendar expansion for {day}: {len(trafo)} rows, expected {len(cmap)*len(transformers)}")
    source_times,_=_simbench_time_index()
    actual_native=pd.to_datetime(trafo.native_time,errors="raise")
    expected_native=pd.to_datetime(trafo.source_profile_index_2016.map(lambda i:source_times.iloc[int(i)]),errors="raise")
    if not actual_native.reset_index(drop=True).equals(expected_native.reset_index(drop=True)):
        raise RuntimeError(f"Native transformer timestamp does not match corrected SimBench source index for {day}")
    trafo=trafo.rename(columns={"target_interval_index_2025_utc":"target_interval_index_global"})
    trafo["target_interval_index"]=trafo.target_interval_index_global.astype(int)-int(cmap.target_interval_index_2025_utc.iloc[0])
    if trafo.groupby("target_interval_index").transformer_id.nunique().min()<50:raise RuntimeError("Native transformer profile mapping is incomplete")
    lp=pd.read_csv(SIMDIR/"LoadProfile.csv",sep=";");rp=pd.read_csv(SIMDIR/"RESProfile.csv",sep=";")
    lp["source_dt"]=pd.to_datetime(lp.time,format="%d.%m.%Y %H:%M");rp["source_dt"]=pd.to_datetime(rp.time,format="%d.%m.%Y %H:%M")
    source_dt=pd.to_datetime(cmap.source_simbench_date_2016)+pd.to_timedelta(cmap.source_quarter_hour_slot.astype(int)*15,unit="m")
    # The native SimBench source profile index is authoritative. Timestamp keys
    # can duplicate around DST in source data, so reindex by verified row index.
    idx=cmap.source_profile_index_2016.astype(int).to_numpy()
    if idx.min()<0 or idx.max()>=len(lp) or len(lp)!=len(rp):raise RuntimeError(f"SimBench profile index outside source table for {day}")
    lp=lp.iloc[idx].reset_index(drop=True);rp=rp.iloc[idx].reset_index(drop=True)
    if not np.array_equal(pd.to_datetime(lp.time,format="%d.%m.%Y %H:%M").to_numpy(),source_dt.to_numpy()) or not np.array_equal(pd.to_datetime(rp.time,format="%d.%m.%Y %H:%M").to_numpy(),source_dt.to_numpy()):raise RuntimeError(f"SimBench profile timestamp does not match mapped source date/slot for {day}")
    ts=pd.date_range(day_start,periods=96,freq="15min")
    price=pd.read_csv(PREP/"Processed_CAISO_SP15_Prices_2025.csv");price["ts"]=pd.to_datetime(price.interval_start_utc,utc=True);price=price.set_index("ts").reindex(ts).reset_index(names="ts")
    carbon=pd.read_csv(PREP/"Processed_Carbon_Intensity_2025.csv");carbon["ts"]=pd.to_datetime(carbon.interval_start_utc,utc=True);carbon=carbon.set_index("ts").reindex(ts).reset_index(names="ts")
    if price.price_usd_per_kwh.isna().any() or carbon.carbon_intensity_tonnes_per_mwh.isna().any():raise RuntimeError(f"Price/carbon missing inside usable graph window {day}; no interpolation")
    from pignn_v2g.dataset_loader import load_window,load_dynamic_session_edges
    graph=load_window(GRAPH,day,training_only=(split=="train"))
    dynamic=load_dynamic_session_edges(GRAPH,day,split="train") if split=="train" else _load_split_dynamic_edges(day,split)
    unserved=int(_unserved_arrival_count_by_date(split).get(day,0))
    refdir=OUT/"Reference_Cache"/f"split={split}"/f"date={day}"
    network_inputs=_aggregate_network_inputs(lp,rp,cmap)
    ctx=TrainingWindowContext(day,mr,graph,dynamic,sessions,intervals,cmap,trafo,lp,rp,network_inputs,price,carbon,refdir,pd.DataFrame(),unserved,
      {"partition":split,"session_cache_manifest":cache_manifest,"session_sha256":sessions_hash,"calendar_map_status":"provisional approval pending","calendar_source_date_slot_index_mismatch_count":int(cmap.source_date_slot_index_mismatch.sum()),"simbench_source_profile_indices":idx.tolist(),"source_profile_timestamps":source_dt.astype(str).tolist(),"graph_nodes":sum(v.num_nodes for _,v in graph.node_items()),"dynamic_relation_pairs":int(dynamic["edge_index"].shape[1]),"pre_roll_active_session_count":int((sessions.arrival_utc<day_start).sum()),"post_horizon_session_count":int((sessions.departure_utc>day_end).sum()),"initial_soc_source":"provisional 0.50 fleet assumption; no measured SOC and no fabricated inter-window driving energy","state_policy":"continuous state is maintained within each 96-interval window; prior-window EV state is unavailable and reported as an initialization limitation"})
    if generate_reference:ctx.reference_dispatch=_build_reference(ctx,force=force_reference)
    return ctx

if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument("--date",required=True);ap.add_argument("--no-reference",action="store_true");ap.add_argument("--force-reference",action="store_true");a=ap.parse_args()
    c=build_training_window_context(a.date,generate_reference=not a.no_reference,force_reference=a.force_reference)
    print(json.dumps({"date":c.date_utc,"sessions":len(c.sessions),"active_by_interval":[len(x) for x in c.interval_sessions],"mapped_profile_indices":c.calendar_map.source_profile_index_2016.astype(int).tolist(),"unserved_arrival_count":c.unserved_arrival_count,"reference_rows":len(c.reference_dispatch),"provenance":c.provenance},indent=2,default=str))
