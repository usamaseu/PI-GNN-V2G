import os
"""Low-memory streaming Point30B.5 charge-time coordination stage.

Standard-library CSV/gzip implementation: no NumPy, pandas, PyTorch or pandapower.
The V2G schedule is retained from verified Point30B.4. Charge energy is moved
only between connected intervals of the same EV session, with original FMM and
EIA profiles, exact overlap, per-session energy, SOC, power and fixed-Q limits.
"""
import csv,gzip,json,math,hashlib,time,os,sys
from pathlib import Path
import psutil

ROOT=Path((os.environ.get("PIGNN_V2G_ROOT", Path(__file__).resolve().parents[3])));OPT=ROOT/"36_Final_Table_Based_Model"/"02_Optimization"
OUT=OPT/"Point30B5_Joint_Optimization";P1=OPT/"Point30B1_SOC_Improvement";P2=OPT/"Point30B2_V2G_Improvement";P4=OPT/"Point30B4_Peak_and_Environmental"
DATE="2025-09-22";DT=.25;RAM_MIN=2.30*(1024**3);EPS=1e-9
SOURCE=P4/f"Point30B4_PeakAware_Dispatch_{DATE}.csv.gz";DEST=OUT/f"Point30B5_Joint_Dispatch_CorrectedUnits_{DATE}.csv.gz"

def guard(stage):
    free=psutil.virtual_memory().available
    if free<RAM_MIN:raise MemoryError(f"RAM guard at {stage}: {free/(1024**3):.3f} GiB; required 2.30 GiB")
    return free/(1024**3)
def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def f(x,default=0.):
    try:return float(x) if x not in (None,"") else default
    except (TypeError,ValueError):return default
def load_profiles():
    ac=list(csv.DictReader(open(P4/"Point30B4_Native_AC_96_Interval_Profile.csv",newline="",encoding="utf-8-sig")))
    p=[0.]*96
    for r in ac:p[int(r["interval_index"])]=f(r["external_grid_P_MW"])
    price_rows=[r for r in csv.DictReader(open(ROOT/"03_CAISO_Electricity_Prices"/"FMM_2025_daily"/"CAISO_FMM_20250922_UTC.csv",newline="",encoding="utf-8-sig")) if r["hub"]=="SP15"]
    price_rows.sort(key=lambda r:r["interval_start_utc"]);price=[f(r["lmp_usd_per_mwh"]) for r in price_rows]
    eia={}
    for r in csv.DictReader(open(P4/"EIA_Emission_Factors_20250922.csv",newline="",encoding="utf-8-sig")):
        eia[r["timestamp_utc"][:13]]=f(r["co2_intensity_lbs_per_kWh"])
    carbon=[]
    for k in range(96):carbon.append(eia[f"2025-09-22T{k//4:02d}"] if f"2025-09-22T{k//4:02d}" in eia else eia.get(f"2025-09-22 {k//4:02d}",0.))
    if len(price)!=96 or len(ac)!=96 or any(x<=0 for x in carbon):raise ValueError("Incomplete price/carbon/native AC interval vectors")
    return p,price,carbon,ac
def load_fixed_q():
    q={};limits={}
    with open(P2/f"Point30B2_Transformer_FixedQ_Verification_{DATE}.csv",newline="",encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            k=int(r["interval_index"]);tr=r["transformer_id"]
            p=f(r["native_p_kw"]);qv=f(r["native_q_kvar"]);rating=f(r["rating_kva"])
            pmax=math.sqrt(max(rating*rating-qv*qv,0.))-p
            q[(k,tr)]=pmax;limits[(k,tr)]=[p,qv,rating]
    return q,limits
def event_from_row(r):
    return {"session_id":r["session_id"],"synthetic_ev_id":r["synthetic_ev_id"],"transformer_id":r["transformer_id"],"interval_index":int(r["interval_index"]),
      "overlap_hours":f(r["overlap_hours"]),"charge_grid_kWh":f(r["charge_grid_kWh"]),"discharge_grid_kWh":f(r["discharge_grid_kWh"]),
      "max_charge_kW":f(r["max_charge_kW"]),"battery_capacity_kWh":f(r["battery_capacity_kWh"]),"minimum_SOC":f(r["minimum_SOC"]),"maximum_SOC":f(r["maximum_SOC"]),"charge_efficiency":f(r["charge_efficiency"]),"discharge_efficiency":f(r["discharge_efficiency"]),
      "daily_grid_discharge_limit_kWh":f(r.get("daily_grid_discharge_limit_kWh")),"V2G_eligible":r.get("V2G_eligible","False"),"bidirectional_port_compatible":r.get("bidirectional_port_compatible","False"),
      "max_discharge_kW":f(r.get("max_discharge_kW")),"departure_SOC_target":f(r.get("departure_SOC_target"))}
def main():
    started=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True);ram0=guard("streaming optimizer start")
    P,price,ci,ac=load_profiles();qcap,qmeta=load_fixed_q();src_hash=sha(SOURCE)
    peak_ix=sorted(range(96),key=lambda k:P[k],reverse=True)[:8];peakset=set(peak_ix)
    # First streaming pass: retain only the eight highest-import intervals and
    # aggregate fixed-Q transformer net power over the full schedule.
    events={k:[] for k in peak_ix};trnet={};source_session_max_price={};source_session_max_ci={};all_total=[0.,0.];rowcount=0
    with gzip.open(SOURCE,"rt",newline="",encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            rowcount+=1;k=int(r["interval_index"]);tr=r["transformer_id"];ch=f(r["charge_grid_kWh"]);dis=f(r["discharge_grid_kWh"])
            trnet[(k,tr)]=trnet.get((k,tr),0.)+(ch-dis)/DT
            all_total[0]+=ch;all_total[1]+=dis
            if k in peakset:
                e=event_from_row(r);events[k].append(e)
                if ch>EPS:
                    sid=e["session_id"];source_session_max_price[sid]=max(source_session_max_price.get(sid,-1e30),price[k]);source_session_max_ci[sid]=max(source_session_max_ci.get(sid,-1e30),ci[k])
    # Existing network fixed-Q screen must pass before changing the schedule.
    pre_over=[]
    for key,net in trnet.items():
        lim=qcap.get(key)
        if lim is not None and net>lim+1e-5:pre_over.append((key,lim-net))
    if pre_over:raise RuntimeError(f"Source schedule already has {len(pre_over)} fixed-Q transformer overloads")
    source_sids=set(source_session_max_price)
    # Select a low-price/low-carbon target from real interval prices and exact
    # connection rows. The second pass accumulates target capacity without
    # retaining the full dataset.
    target_cap={k:0. for k in range(96)};target_count={k:0 for k in range(96)}
    with gzip.open(SOURCE,"rt",newline="",encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            sid=r["session_id"]
            if sid not in source_sids:continue
            k=int(r["interval_index"])
            if k in peakset or f(r["overlap_hours"])<=0 or f(r["discharge_grid_kWh"])>EPS:continue
            if price[k]>=source_session_max_price[sid]-1e-12 or ci[k]>source_session_max_ci[sid]+1e-12 or P[k]>=max(P[s] for s in peak_ix):continue
            spare=max(0.,f(r["max_charge_kW"])*f(r["overlap_hours"])-f(r["charge_grid_kWh"]))
            if spare>1e-8:target_cap[k]+=spare;target_count[k]+=1
    targets=[k for k in range(96) if target_cap[k]>1e-6]
    if not targets:raise RuntimeError("No source-session connected interval has spare charging power and lower price/carbon")
    targets.sort(key=lambda k:(price[k],ci[k],P[k]));target_k=targets[0]
    # Target slot records for affected sessions only.
    target_rows={};source_sids=set()
    for k in peak_ix:
        for e in events[k]:
            if e["charge_grid_kWh"]>EPS:source_sids.add(e["session_id"])
    with gzip.open(SOURCE,"rt",newline="",encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            if int(r["interval_index"])==target_k and r["session_id"] in source_sids:target_rows[r["session_id"]]=event_from_row(r)
    # Determine EVs that can move energy, then retain state deltas only for them.
    ev_interest=set()
    for k,elist in events.items():
        for e in elist:
            t=target_rows.get(e["session_id"])
            if e["charge_grid_kWh"]>EPS and t and t["overlap_hours"]>0 and t["discharge_grid_kWh"]<=EPS:ev_interest.add(e["synthetic_ev_id"])
    cap_ev={};min_ev={};max_ev={};delta_ev={ev:[0.]*96 for ev in ev_interest};stored_soc={ev:[None]*96 for ev in ev_interest}
    with gzip.open(SOURCE,"rt",newline="",encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            ev=r["synthetic_ev_id"]
            if ev not in ev_interest:continue
            k=int(r["interval_index"]);cap_ev[ev]=f(r["battery_capacity_kWh"]);min_ev[ev]=f(r["minimum_SOC"]);max_ev[ev]=f(r["maximum_SOC"])
            delta_ev[ev][k]+=f(r["charge_grid_kWh"])*f(r["charge_efficiency"])-f(r["discharge_grid_kWh"])/max(f(r["discharge_efficiency"]),1e-12)
            if r.get("soc_after_point30b4",""):
                val=f(r["soc_after_point30b4"]);prior=stored_soc[ev][k]
                if prior is not None and abs(prior-val)>1e-7:raise RuntimeError("inconsistent same-EV same-interval SOC values")
                stored_soc[ev][k]=val
    soc={}
    for ev,ds in delta_ev.items():
        cap=cap_ev[ev]
        if cap<=0:raise ValueError("Invalid EV capacity")
        x=.50;arr=[]
        for k in range(96):x+=ds[k]/cap;arr.append(x)
        soc[ev]=arr
        for k,sv in enumerate(stored_soc[ev]):
            if sv is not None and abs(sv-arr[k])>5e-5:raise RuntimeError(f"state-engine recurrence mismatch EV={ev} interval={k} abs={abs(sv-arr[k])}")
    # Ensure target availability is not counted twice when two source intervals
    # from the same session feed the selected target.
    target_energy_used={sid:0. for sid in target_rows}
    moved=[];moved_interval=[0.]*96;estimated=P[:];iterations=0;stages=0
    while iterations<20000:
        src_k=max(range(96),key=lambda k:estimated[k]);srcp=estimated[src_k]
        if src_k==target_k or src_k not in events:break
        lower=[estimated[k] for k in range(96) if estimated[k]<srcp-1e-8]
        if not lower:break
        # Convert MW differences to interval energy: MW * 1000 kW/MW * hours.
        # The prior draft divided by DT/1000, overstating the required shift
        # sixteen-fold for a 15-minute interval.
        nextp=max(lower);need=min((srcp-nextp)*1000.*DT,max(0.,(nextp-estimated[target_k])*1000.*DT))
        if need<=1e-5:break
        candidates=sorted(events[src_k],key=lambda e:e["charge_grid_kWh"],reverse=True);did=False
        for e in candidates:
            if need<=1e-5:break
            if e["charge_grid_kWh"]<=EPS:continue
            sid=e["session_id"];t=target_rows.get(sid)
            if not t or t["overlap_hours"]<=0 or t["discharge_grid_kWh"]>EPS:continue
            if price[target_k]>=price[src_k]-1e-12 or ci[target_k]>ci[src_k]+1e-12:continue
            target_cap_now=max(0.,t["max_charge_kW"]*t["overlap_hours"]-t["charge_grid_kWh"])
            # Fixed-Q target transformer import headroom in grid-side kWh.
            tr=t["transformer_id"];trkey=(target_k,tr);lim=qcap.get(trkey)
            tr_room=max(0.,lim-trnet.get(trkey,0.))*DT if lim is not None else 0.
            ev=e["synthetic_ev_id"];arr=soc[ev];cap=cap_ev[ev];eta=t["charge_efficiency"]
            if target_k>src_k:socroom=max(0.,min(arr[k]-min_ev[ev] for k in range(src_k,target_k))*cap/max(eta,1e-12))
            else:socroom=max(0.,min(max_ev[ev]-arr[k] for k in range(target_k,src_k))*cap/max(eta,1e-12))
            amount=min(e["charge_grid_kWh"],target_cap_now,tr_room,socroom,need)
            if amount<=1e-7:continue
            e["charge_grid_kWh"]-=amount;t["charge_grid_kWh"]+=amount;target_energy_used[sid]+=amount
            if target_k>src_k:
                for j in range(src_k,target_k):arr[j]-=amount*eta/cap
            else:
                for j in range(target_k,src_k):arr[j]+=amount*eta/cap
            source_tr=(src_k,e["transformer_id"]);target_tr=(target_k,tr)
            trnet[source_tr]=trnet.get(source_tr,0.)-amount/DT;trnet[target_tr]=trnet.get(target_tr,0.)+amount/DT
            estimated[src_k]-=amount/(DT*1000.);estimated[target_k]+=amount/(DT*1000.);moved_interval[src_k]-=amount;moved_interval[target_k]+=amount
            moved.append({"session_id":sid,"synthetic_ev_id":ev,"source_interval":src_k,"target_interval":target_k,"grid_energy_shift_kWh":amount,"source_price_USD_per_MWh":price[src_k],"target_price_USD_per_MWh":price[target_k],"source_carbon_intensity_lbs_per_kWh":ci[src_k],"target_carbon_intensity_lbs_per_kWh":ci[target_k],"transformer_id":tr})
            need-=amount;did=True;iterations+=1
        if not did:break
        stages+=1
    # Keep final changes as a small key map; original rows stream through gzip once.
    changes={}
    for k,elist in events.items():
        for e in elist:changes[(e["session_id"],k)]=e
    for sid,e in target_rows.items():changes[(sid,target_k)]=e
    # Verify constraints on changed states and fixed-Q screen.
    soc_viol=0
    for ev,arr in soc.items():
        for k,x in enumerate(arr):
            if stored_soc[ev][k] is not None and (x<min_ev[ev]-1e-8 or x>max_ev[ev]+1e-8):soc_viol+=1
    fq_viol=0;max_loading=0.
    for key,net in trnet.items():
        vals=qmeta.get(key)
        if not vals:continue
        pn,qn,rating=vals;ap=math.sqrt((pn+net)**2+qn**2);max_loading=max(max_loading,100*ap/rating)
        if ap>rating+1e-5:fq_viol+=1
    if soc_viol or fq_viol:raise RuntimeError(f"candidate screening failure SOC={soc_viol} fixedQ={fq_viol}")
    schedule_fields=None;records=0;total_charge=0.;total_dis=0.;charge_power_viol=0;exclusive=0;eligibility=0;session_delta={};energy_resid=0.
    with gzip.open(SOURCE,"rt",newline="",encoding="utf-8-sig") as src,gzip.open(DEST,"wt",newline="",encoding="utf-8",compresslevel=5) as dst:
        reader=csv.DictReader(src);fields=list(reader.fieldnames)+["soc_after_point30b5","point30b5_charge_shift_kWh"]
        writer=csv.DictWriter(dst,fieldnames=fields,extrasaction="ignore");writer.writeheader()
        for r in reader:
            records+=1;k=int(r["interval_index"]);sid=r["session_id"];ev=r["synthetic_ev_id"];key=(sid,k);chg=f(r["charge_grid_kWh"]);origchg=chg
            e=changes.get(key)
            if e:
                chg=e["charge_grid_kWh"]
                r["charge_grid_kWh"]=f"{chg:.12f}"
                h=f(r["overlap_hours"]);r["charge_grid_kW"]=f"{chg/h if h>0 else 0:.12f}"
                r["battery_charge_kWh"]=f"{chg*f(r['charge_efficiency']):.12f}"
            total_charge+=chg;total_dis+=f(r["discharge_grid_kWh"])
            session_delta[sid]=session_delta.get(sid,0.)+(chg-origchg)
            h=f(r["overlap_hours"]);pwr=chg/h if h>0 else 0.
            if pwr>f(r["max_charge_kW"])+1e-7:charge_power_viol+=1
            if chg>EPS and f(r["discharge_grid_kWh"])>EPS:exclusive+=1
            if f(r["discharge_grid_kWh"])>EPS and (r.get("V2G_eligible","False").lower() not in ("true","1") or r.get("bidirectional_port_compatible","False").lower() not in ("true","1")):eligibility+=1
            if ev in soc and stored_soc[ev][k] is not None:r["soc_after_point30b5"]=f"{soc[ev][k]:.12f}"
            else:r["soc_after_point30b5"]=r.get("soc_after_point30b4","")
            r["point30b5_charge_shift_kWh"]=f"{chg-f(r.get('base_charge_grid_kW'))*h-f(r.get('additional_chargeback_grid_kW'))*h:.12f}"
            writer.writerow(r)
    if charge_power_viol or exclusive or eligibility:raise RuntimeError(f"candidate hard check failed power={charge_power_viol} exclusivity={exclusive} eligibility={eligibility}")
    if abs(total_charge-all_total[0])>1e-6 or abs(total_dis-all_total[1])>1e-7:raise RuntimeError("daily charge/discharge energy totals changed")
    with open(OUT/"Joint_Charge_Shift_Log.csv","w",newline="",encoding="utf-8") as fh:
        w=csv.DictWriter(fh,fieldnames=list(moved[0].keys()) if moved else ["session_id","synthetic_ev_id","source_interval","target_interval","grid_energy_shift_kWh"]);w.writeheader();w.writerows(moved)
    summary={"status":"DISPATCH_SCHEDULE_READY_NATIVE_AC_PENDING" if moved else "NO_FEASIBLE_CHARGE_SHIFT; Point30B4 remains candidate","partition":"validation","date_utc":DATE,"frozen_test_accessed":False,"method":"Streaming greedy peak equalization; same-session charge redistribution to lowest-priced feasible interval with lower/equal EIA carbon factor; heuristic, not globally optimal","unit_correction":"MW-to-kWh interval conversion corrected; native AC still required","source_schedule_sha256":src_hash,"source_intervals_considered":peak_ix,"selected_target_interval":target_k,"source_rows_scanned":rowcount,"changed_interval_indices":sorted({int(x) for x in range(96) if abs(moved_interval[x])>1e-8}),"moved_sessions":len(moved),"shifted_energy_kWh":sum(x["grid_energy_shift_kWh"] for x in moved),"estimated_peak_before_MW":max(P),"estimated_peak_after_MW":max(estimated),"estimated_peak_after_interval":max(range(96),key=lambda k:estimated[k]),"grid_charge_kWh":total_charge,"grid_discharge_kWh":total_dis,"charge_energy_conservation_residual_kWh":total_charge-all_total[0],"V2G_energy_conservation_residual_kWh":total_dis-all_total[1],"SOC_violation_records_candidate_EVs":soc_viol,"charging_power_violations":charge_power_viol,"simultaneous_charge_discharge_records":exclusive,"eligibility_port_violations":eligibility,"fixedQ_transformer_overload_intervals":fq_viol,"max_fixedQ_transformer_loading_pct":max_loading,"initial_SOC_assumption":0.50,"schedule_path":str(DEST),"schedule_sha256":sha(DEST),"ram_start_available_GiB":ram0,"ram_after_write_GiB":guard("candidate persisted"),"optimizer_runtime_seconds":time.perf_counter()-started,"native_AC":"separate worker required for changed intervals; candidate not final until AC succeeds"}
    (OUT/"Joint_Optimization_Verification.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2),flush=True)
if __name__=="__main__":main()
