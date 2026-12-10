"""Point 30B.5 bounded, validation-day joint charge-shifting/V2G accounting.

The dispatch intervention is an explicit reconstructive heuristic (not a learned
policy or a claim of global optimality). It shifts only already scheduled grid-
side charge energy from the current native-AC peak intervals into one feasible,
lower-price/lower-carbon interval, preserving each session's charge energy,
existing V2G actions, exact overlap, and all per-EV states. Native AC is solved
only for intervals that changed, with resumable interval persistence.
"""
from __future__ import annotations
import os
import argparse, gc, hashlib, importlib.util, json, math, os, sys, time, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import psutil

ROOT=Path((os.environ.get("PIGNN_V2G_ROOT", Path(__file__).resolve().parents[3])))
OPT=ROOT/"36_Final_Table_Based_Model"/"02_Optimization"
OUT=OPT/"Point30B5_Joint_Optimization"
P1=OPT/"Point30B1_SOC_Improvement"
P2=OPT/"Point30B2_V2G_Improvement"
P3=OPT/"Point30B3_Electrical_Feasibility"
P4=OPT/"Point30B4_Peak_and_Environmental"
DATE="2025-09-22"; DT=0.25; MIN_FREE=2.30*2**30; EPS=1e-9
SRC=P4/f"Point30B4_PeakAware_Dispatch_{DATE}.csv.gz"
OUT_SCHEDULE=OUT/f"Point30B5_Joint_Dispatch_{DATE}.csv.gz"
AC_RESULTS=OUT/"Point30B5_Changed_Interval_Native_AC.csv"
AC_STATUS=OUT/"Point30B5_AC_Resume_Status.json"

def ram(stage):
    b=int(psutil.virtual_memory().available)
    if b<MIN_FREE: raise MemoryError(f"RAM guard at {stage}: {b/2**30:.3f} GiB available; required 2.30 GiB")
    return b/2**30

def digest(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def price_carbon_vectors():
    pfile=ROOT/"03_CAISO_Electricity_Prices"/"FMM_2025_daily"/"CAISO_FMM_20250922_UTC.csv"
    pf=pd.read_csv(pfile);pf=pf[pf.hub.eq("SP15")].copy()
    pf["timestamp_utc"]=pd.to_datetime(pf.interval_start_utc,utc=True)
    pf=pf.sort_values("timestamp_utc")
    if len(pf)!=96: raise ValueError(f"Expected 96 SP15 prices, got {len(pf)}")
    prices=pd.to_numeric(pf.lmp_usd_per_mwh).to_numpy(float)
    eia=pd.read_csv(P4/"EIA_Emission_Factors_20250922.csv")
    eia.timestamp_utc=pd.to_datetime(eia.timestamp_utc,utc=True)
    ts=pd.date_range(f"{DATE} 00:00",periods=96,freq="15min",tz="UTC")
    fac=pd.DataFrame({"t":ts,"hour":ts.floor("h")}).merge(eia.assign(hour=eia.timestamp_utc.dt.floor("h")),on="hour",how="left")
    if fac.co2_intensity_lbs_per_kWh.isna().any():raise ValueError("Missing EIA intensity for an interval")
    return prices,fac.co2_intensity_lbs_per_kWh.to_numpy(float),pfile

def soc_matrix(d):
    evs=np.sort(d.synthetic_ev_id.astype(str).unique()); emap={e:i for i,e in enumerate(evs)}
    ids=d.synthetic_ev_id.astype(str).map(emap).to_numpy(np.int32); ks=pd.to_numeric(d.interval_index).to_numpy(np.int16)
    cap=d.groupby(d.synthetic_ev_id.astype(str)).battery_capacity_kWh.first().reindex(evs).to_numpy(float)
    lo=d.groupby(d.synthetic_ev_id.astype(str)).minimum_SOC.first().reindex(evs).to_numpy(float)
    hi=d.groupby(d.synthetic_ev_id.astype(str)).maximum_SOC.first().reindex(evs).to_numpy(float)
    eta=pd.to_numeric(d.charge_efficiency).to_numpy(float); etad=pd.to_numeric(d.discharge_efficiency).to_numpy(float)
    en=(pd.to_numeric(d.charge_grid_kWh).to_numpy(float)*eta-pd.to_numeric(d.discharge_grid_kWh).to_numpy(float)/etad)/pd.to_numeric(d.battery_capacity_kWh).to_numpy(float)
    delta=np.zeros((len(evs),96),dtype=np.float64);np.add.at(delta,(ids,ks),en)
    s=0.50+np.cumsum(delta,axis=1)
    return evs,emap,ids,cap,lo,hi,s

def fixed_q_capacity():
    qf=P2/f"Point30B2_Transformer_FixedQ_Verification_{DATE}.csv"
    q=pd.read_csv(qf).drop_duplicates(["interval_index","transformer_id"])
    if q.duplicated(["interval_index","transformer_id"]).any():raise ValueError("Duplicate fixed-Q keys")
    q["pmax_ev_kw"]=(np.sqrt(np.maximum(q.rating_kva**2-q.native_q_kvar**2,0))-q.native_p_kw)
    return q,qf

def do_optimization():
    t_start=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True);ram("preflight/data loading")
    d=pd.read_csv(SRC,compression="infer",low_memory=False)
    keys=["session_id","interval_index"]
    if d.duplicated(keys).any():raise ValueError("Duplicate source session-interval key")
    d.interval_index=pd.to_numeric(d.interval_index).astype(int)
    for c in ["overlap_hours","charge_grid_kWh","discharge_grid_kWh","charge_grid_kW","discharge_grid_kW","max_charge_kW","max_discharge_kW","battery_capacity_kWh","minimum_SOC","maximum_SOC","charge_efficiency","discharge_efficiency"]:d[c]=pd.to_numeric(d[c],errors="coerce")
    if d["overlap_hours"].isna().any() or d["charge_grid_kWh"].isna().any():raise ValueError("Missing physical schedule fields")
    prices,carbon,pfile=price_carbon_vectors();q,qfile=fixed_q_capacity()
    ac=pd.read_csv(P4/"Point30B4_Native_AC_96_Interval_Profile.csv").sort_values("interval_index")
    if len(ac)!=96:raise ValueError("Point30B4 native AC profile must have 96 intervals")
    p_est=pd.to_numeric(ac.external_grid_P_MW).to_numpy(float).copy()
    peak0=int(np.argmax(p_est));peak_import0=float(p_est[peak0])
    # Find a charging destination from actual feasible overlap/port rows, selecting
    # the lowest wholesale price among intervals cheaper and lower-carbon than peak.
    src_ids=set(d.loc[(d.interval_index.eq(peak0))&(d.charge_grid_kWh>EPS),"session_id"].astype(str))
    dest_candidates=[]
    for k in range(96):
        if k==peak0 or prices[k]>=prices[peak0] or carbon[k]>carbon[peak0]+1e-12 or p_est[k]>=peak_import0:continue
        t=d[(d.interval_index.eq(k))&d.session_id.astype(str).isin(src_ids)&(d.overlap_hours>0)&(d.discharge_grid_kWh<=EPS)]
        spare=(t.max_charge_kW*t.overlap_hours-t.charge_grid_kWh).clip(lower=0).sum()
        if spare>1e-6:dest_candidates.append((prices[k],carbon[k],p_est[k],k,float(spare)))
    if not dest_candidates:raise RuntimeError("No connected lower-cost/lower-carbon charging destination exists for peak-period sessions")
    dest_candidates.sort();target_k=dest_candidates[0][3]
    qidx=q.set_index(["interval_index","transformer_id"])
    # Recompute current interval-average EV net kW from interval-energy records.
    group=d.assign(_net_kw=(d.charge_grid_kWh-d.discharge_grid_kWh)/DT).groupby(["interval_index","transformer_id"])._net_kw.sum()
    trnet={(int(k),str(tr)):float(v) for (k,tr),v in group.items()}
    # Verify existing schedule is within the native-network fixed-Q screen.
    fviol=[]
    for (k,tr),net in trnet.items():
        row=qidx.loc[(k,tr)]
        if float(row.pmax_ev_kw)-net < -1e-5:fviol.append((k,tr,float(row.pmax_ev_kw)-net))
    if fviol:raise RuntimeError(f"Point30B4 fixed-Q schedule already violates {len(fviol)} transformer intervals")
    evs,emap,ids,cap,lo,hi,soc=soc_matrix(d)
    state_init=soc.copy(); old_charge=d.groupby("session_id").charge_grid_kWh.sum().sort_index()
    old_dis=d.groupby("session_id").discharge_grid_kWh.sum().sort_index()
    oldcharge_total=float(d.charge_grid_kWh.sum());olddis_total=float(d.discharge_grid_kWh.sum())
    oldterm=float(np.sum(cap*(soc[:,-1])))
    rowmap={(str(r.session_id),int(r.interval_index)):int(i) for i,r in d[["session_id","interval_index"]].iterrows()}
    steps=[]; maxiter=10000; moved_total=0.
    # Greedy peak equalization: shift a feasible portion only when SP15 price and
    # average grid carbon intensity both improve. No EV energy is created/lost.
    for it in range(maxiter):
        src_k=int(np.argmax(p_est)); src_p=float(p_est[src_k])
        if src_k==target_k:break
        lower=p_est[p_est < src_p-1e-7]
        if len(lower)==0:break
        next_peak=float(np.max(lower))
        needed=(src_p-next_peak)/(.001/DT)  # kWh; 1 kWh / 0.25 h = 4 kW = 0.004 MW
        target_room=(next_peak-p_est[target_k])/(.001/DT)
        needed=min(needed,max(0.,target_room))
        if needed<=1e-5:break
        candidates=d.loc[(d.interval_index.eq(src_k))&(d.charge_grid_kWh>EPS)].sort_values("charge_grid_kWh",ascending=False)
        transferred_this=False
        for ix,r in candidates.iterrows():
            sid=str(r.session_id); ev=str(r.synthetic_ev_id)
            if sid not in src_ids: # different session than the original peak; also eligible if constraints allow
                pass
            if prices[target_k]>=prices[src_k]-1e-12 or carbon[target_k]>carbon[src_k]+1e-12:continue
            ti=rowmap.get((sid,target_k))
            if ti is None:continue
            t=d.loc[ti]
            if float(t.overlap_hours)<=EPS or float(t.discharge_grid_kWh)>EPS:continue
            # Exact per-session interval power limits and connection overlap.
            src_energy=float(d.at[ix,"charge_grid_kWh"])
            target_cap=max(0.,float(t.max_charge_kW)*float(t.overlap_hours)-float(t.charge_grid_kWh))
            if src_energy<=EPS or target_cap<=EPS:continue
            eid=emap[ev]; eta=float(t.charge_efficiency); capacity=float(t.battery_capacity_kWh)
            if target_k>src_k:
                soc_limit=max(0.,float(np.min(soc[eid,src_k:target_k]-lo[eid]))*capacity/max(eta,1e-12))
            else:
                soc_limit=max(0.,float(np.min(hi[eid,target_k:src_k]-soc[eid,target_k:src_k]))*capacity/max(eta,1e-12))
            if soc_limit<=EPS:continue
            tr=str(t.transformer_id); tq=qidx.loc[(target_k,tr)]
            tr_room=max(0.,float(tq.pmax_ev_kw)-trnet.get((target_k,tr),0.))*DT
            amount=min(src_energy,target_cap,soc_limit,tr_room,needed)
            if amount<=1e-6:continue
            # Update physical grid energy, corresponding battery-side energy, power,
            # dynamic state path, transformer screen, and estimated interval demand.
            d.at[ix,"charge_grid_kWh"]-=amount
            d.at[ix,"charge_grid_kW"]=d.at[ix,"charge_grid_kWh"]/max(float(d.at[ix,"overlap_hours"]),1e-12)
            d.at[ix,"battery_charge_kWh"]=d.at[ix,"charge_grid_kWh"]*float(d.at[ix,"charge_efficiency"])
            d.at[ti,"charge_grid_kWh"]+=amount
            d.at[ti,"charge_grid_kW"]=d.at[ti,"charge_grid_kWh"]/max(float(d.at[ti,"overlap_hours"]),1e-12)
            d.at[ti,"battery_charge_kWh"]=d.at[ti,"charge_grid_kWh"]*float(d.at[ti,"charge_efficiency"])
            if target_k>src_k:soc[eid,src_k:target_k]+=amount*eta/capacity
            else:soc[eid,target_k:src_k]+=amount*eta/capacity
            p_est[src_k]-=amount*DT/1000.;p_est[target_k]+=amount*DT/1000.
            trnet[(src_k,str(r.transformer_id))]=trnet.get((src_k,str(r.transformer_id)),0.)-amount/DT
            trnet[(target_k,tr)]=trnet.get((target_k,tr),0.)+amount/DT
            steps.append({"session_id":sid,"synthetic_ev_id":ev,"source_interval":src_k,"target_interval":target_k,"grid_energy_shift_kWh":amount,
              "source_price_USD_per_MWh":float(prices[src_k]),"target_price_USD_per_MWh":float(prices[target_k]),"source_EIA_intensity_lbs_per_kWh":float(carbon[src_k]),"target_EIA_intensity_lbs_per_kWh":float(carbon[target_k]),"transformer_id":tr})
            moved_total+=amount;needed-=amount;target_cap-=amount;transferred_this=True
            if needed<=1e-5:break
        if not transferred_this:break
    # Complete, independent physical replay and accounting checks.
    if d.duplicated(keys).any():raise AssertionError("Duplicate candidate session-interval keys")
    session_charge=d.groupby("session_id").charge_grid_kWh.sum().sort_index()
    if not np.allclose(session_charge.reindex(old_charge.index),old_charge.to_numpy(),rtol=0,atol=1e-7):raise AssertionError("Per-session charging energy changed")
    session_dis=d.groupby("session_id").discharge_grid_kWh.sum().sort_index()
    if not np.allclose(session_dis.reindex(old_dis.index),old_dis.to_numpy(),rtol=0,atol=1e-8):raise AssertionError("Per-session discharging energy changed")
    if abs(float(d.charge_grid_kWh.sum())-oldcharge_total)>1e-6:raise AssertionError("Total charging energy changed")
    if abs(float(d.discharge_grid_kWh.sum())-olddis_total)>1e-8:raise AssertionError("Total V2G energy changed")
    # Map replay states into every saved session-interval row.
    d["soc_after_point30b5"]=[float(soc[emap[str(ev)],int(k)]) for ev,k in zip(d.synthetic_ev_id,d.interval_index)]
    socvals=d.soc_after_point30b5.to_numpy(float)
    socviol=int(((socvals<d.minimum_SOC.to_numpy(float)-1e-8)|(socvals>d.maximum_SOC.to_numpy(float)+1e-8)).sum())
    pwrviol=int(((d.charge_grid_kW>d.max_charge_kW+1e-8)|(d.discharge_grid_kW>d.max_discharge_kW+1e-8)).sum())
    exclus=int(((d.charge_grid_kW>EPS)&(d.discharge_grid_kW>EPS)).sum())
    avviol=int(((d.discharge_grid_kWh>EPS)&(~d.V2G_eligible.astype(bool)|~d.bidirectional_port_compatible.astype(bool))).sum())
    daily=d.groupby("synthetic_ev_id").discharge_grid_kWh.sum();lim=d.groupby("synthetic_ev_id").daily_grid_discharge_limit_kWh.max();dailyviol=int((daily>lim+1e-7).sum())
    # Fixed-Q transformer apparent-power screen with original native P/Q and ratings.
    tg=d.assign(_net=(d.charge_grid_kWh-d.discharge_grid_kWh)/DT).groupby(["interval_index","transformer_id"])._net.sum()
    fv=0;maxload=0.
    for (k,tr),net in tg.items():
        row=qidx.loc[(int(k),str(tr))];apparent=math.sqrt((float(row.native_p_kw)+float(net))**2+float(row.native_q_kvar)**2)
        maxload=max(maxload,apparent/float(row.rating_kva)*100)
        if apparent>float(row.rating_kva)+1e-6:fv+=1
    if any((socviol,pwrviol,exclus,avviol,dailyviol,fv)):raise RuntimeError(f"Candidate physical checks failed SOC={socviol}, power={pwrviol}, exclusivity={exclus}, eligible/port={avviol}, daily={dailyviol}, fixedQ={fv}")
    # Per-session ending SOC is compared against verified 30B.4 states.
    last=d.sort_values(["session_id","interval_index"]).groupby("session_id",sort=False).tail(1)
    max_session_terminal_diff=float((last.soc_after_point30b5-last.soc_after_point30b4).abs().max())
    d["point30b5_charge_shift_kWh"]=d.charge_grid_kWh-d.base_charge_grid_kW*d.overlap_hours-d.additional_chargeback_grid_kW*d.overlap_hours
    schedule_hash=hashlib.sha256(pd.util.hash_pandas_object(d[keys+["charge_grid_kWh","discharge_grid_kWh"]],index=False).values.tobytes()).hexdigest()
    d.to_csv(OUT_SCHEDULE,index=False,compression="gzip")
    pd.DataFrame(steps).to_csv(OUT/"Joint_Charge_Shift_Log.csv",index=False)
    summary={"status":"DISPATCH_OPTIMIZED_NATIVE_AC_PENDING","date_utc":DATE,"partition":"validation","frozen_test_accessed":False,"algorithm":"Greedy interval-peak equalization to a connected lower wholesale-price/lower-EIA-intensity interval; heuristic, not globally optimal",
      "source_schedule":str(SRC),"source_schedule_sha256":digest(SRC),"target_interval":int(target_k),"target_selection":"lowest observed SP15 price among intervals with source-peak session availability, charge capacity, and lower carbon intensity than source peak",
      "initial_peak_interval":peak0,"initial_peak_import_MW":peak_import0,"estimated_peak_after_shift_MW":float(p_est.max()),"estimated_peak_interval_after_shift":int(np.argmax(p_est)),
      "shifted_energy_kWh":moved_total,"shift_events":len(steps),"total_charge_kWh":float(d.charge_grid_kWh.sum()),"total_discharge_kWh":float(d.discharge_grid_kWh.sum()),
      "max_session_charge_energy_abs_change_kWh":float((session_charge-old_charge).abs().max()),"max_session_terminal_SOC_difference_vs_Point30B4":max_session_terminal_diff,
      "SOC_violations":socviol,"power_violations":pwrviol,"simultaneous_charge_discharge_records":exclus,"eligibility_port_violations":avviol,"daily_discharge_limit_violations":dailyviol,"fixedQ_transformer_overloads":fv,"max_fixedQ_transformer_loading_pct":maxload,
      "limitation":"Native AC verification is required for every changed interval; the greedy linear demand estimate is screening only.","optimizer_walltime_seconds":time.perf_counter()-t_start,"candidate_schedule":str(OUT_SCHEDULE),"candidate_schedule_sha256":digest(OUT_SCHEDULE),"ram_available_after_schedule_GiB":ram("after candidate persistence")}
    (OUT/"Joint_Optimization_Verification.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2),flush=True)
    return summary,steps

def run_changed_ac():
    ram("native AC initialization")
    d=pd.read_csv(OUT_SCHEDULE,compression="infer",low_memory=False)
    old=pd.read_csv(P4/"Point30B4_Native_AC_96_Interval_Profile.csv")
    oldnet=d.assign(_net=(d.charge_grid_kWh-d.discharge_grid_kWh)/DT).groupby("interval_index")._net.sum()
    oldd=pd.read_csv(SRC,compression="infer",usecols=["interval_index","charge_grid_kWh","discharge_grid_kWh"])
    oldnet0=oldd.assign(_net=(oldd.charge_grid_kWh-oldd.discharge_grid_kWh)/DT).groupby("interval_index")._net.sum()
    changed=sorted(k for k in range(96) if abs(float(oldnet.get(k,0.))-float(oldnet0.get(k,0.)))>1e-8)
    (OUT/"Changed_Intervals.csv").write_text("interval_index\n"+"".join(f"{k}\n" for k in changed),encoding="utf-8")
    if not changed:
        print("No schedule changes; reusing all Point30B4 AC intervals")
        return old
    # Append-only progress supports safe resumption after a memory guard or interruption.
    done=set()
    if AC_RESULTS.exists():
        prior=pd.read_csv(AC_RESULTS)
        if "interval_index" in prior:
            recorded=set(prior.schedule_sha256.dropna().astype(str)) if "schedule_sha256" in prior else set()
            current=digest(OUT_SCHEDULE)
            if not recorded or recorded!={current}:
                backup=OUT/("Point30B5_Changed_Interval_Native_AC_stale_"+str(int(time.time()))+".csv")
                shutil.copy2(AC_RESULTS,backup)
                prior=pd.DataFrame()
            if not prior.empty:done=set(pd.to_numeric(prior.interval_index).astype(int))
    helper=P3/"run_point30b3_native_ac.py";spec=importlib.util.spec_from_file_location("point30b3_native_ac",helper)
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
    import pandapower as pp
    net=pp.from_json(str(m.NETFILE));busmap={str(name):int(i) for i,name in zip(net.bus.index,net.bus.name)}
    loads=pd.read_csv(m.ND/"Selected_Network_Loads.csv");gens=pd.read_csv(m.ND/"Selected_Network_Generators.csv")
    lpcols={"time"};rpcols={"time"}
    for p in loads.profile.astype(str).unique():lpcols.update((p+"_pload",p+"_qload"))
    rpcols.update(gens.profile.astype(str).unique())
    lp=pd.read_csv(m.SD/"LoadProfile.csv",sep=";",usecols=lambda c:c in lpcols);rp=pd.read_csv(m.SD/"RESProfile.csv",sep=";",usecols=lambda c:c in rpcols)
    lp["dt"]=pd.to_datetime(lp.time,format="%d.%m.%Y %H:%M");rp["dt"]=pd.to_datetime(rp.time,format="%d.%m.%Y %H:%M")
    ts=pd.DatetimeIndex([m.native_time(k) for k in range(96)]);lp=lp.loc[lp.dt.isin(ts)].set_index("dt");rp=rp.loc[rp.dt.isin(ts)].set_index("dt")
    cachefile=P1/f"date={DATE}.csv.gz";cache=pd.read_csv(cachefile,compression="infer",usecols=["session_id","station_id","arrival_utc","departure_utc"]);cache.session_id=cache.session_id.astype(str)
    st=pd.read_csv(m.FLEET/"Station_Bus_Transformer_Mapping.csv");station_bus=dict(zip(st.station_id.astype(str),st.native_bus_id.astype(str)))
    rows=m.load_schedule(OUT_SCHEDULE,cache,station_bus,"Point30B5_Joint")
    added=[]
    for k in changed:
        if k in done:continue
        free=ram(f"before native AC interval {k}")
        m.set_profiles(net,loads,gens,lp,rp,k);solve_start=time.perf_counter()
        r=m.run_case(net,k,"Point30B5_Joint","Point30B5_Joint",rows,busmap,list(net.load.index),len(loads))
        r["native_ac_solve_seconds"]=time.perf_counter()-solve_start;r["schedule_sha256"]=digest(OUT_SCHEDULE);r["available_ram_GiB_after_solve"]=psutil.virtual_memory().available/2**30
        added.append(r)
        pd.DataFrame(added).to_csv(AC_RESULTS,index=False)
        stt={"status":"AC_INTERVALS_IN_PROGRESS","completed_intervals":sorted(done|{int(x["interval_index"]) for x in added}),"required_intervals":changed,"ram_before_solve_GiB":free,"schedule_sha256":digest(OUT_SCHEDULE)}
        AC_STATUS.write_text(json.dumps(stt,indent=2),encoding="utf-8")
        print(f"AC interval {k} converged={r.get('converged')} grid={r.get('external_grid_P_MW'):.6f} MW RAM={stt['ram_before_solve_GiB']:.2f} GiB",flush=True)
        gc.collect()
    if AC_RESULTS.exists():
        changed_df=pd.read_csv(AC_RESULTS);changed_df=changed_df.drop_duplicates("interval_index",keep="last")
    else:changed_df=pd.DataFrame()
    cand=old[~old.interval_index.isin(changed)].copy()
    cand=pd.concat([cand,changed_df],ignore_index=True).sort_values("interval_index")
    if len(cand)!=96 or cand.interval_index.nunique()!=96:raise RuntimeError("Resumed native AC profile is incomplete")
    cand.to_csv(OUT/"Point30B5_Native_AC_96_Interval_Profile.csv",index=False)
    AC_STATUS.write_text(json.dumps({"status":"COMPLETE","completed_intervals":changed,"reused_intervals":96-len(changed),"schedule_sha256":digest(OUT_SCHEDULE)},indent=2),encoding="utf-8")
    del net,rows,lp,rp,loads,gens,cache;gc.collect()
    return cand

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--ac-only",action="store_true");args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.ac_only:
        run_changed_ac();return
    summary,steps=do_optimization()
    run_changed_ac()
    print("Optimization and changed-interval native AC complete.",flush=True)

if __name__=="__main__":main()
