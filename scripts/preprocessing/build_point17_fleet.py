import os
"""Reproducible Point 17 fleet construction; source network and raw data are read-only."""
from pathlib import Path
from datetime import datetime,date,timedelta,time as dtime
from zoneinfo import ZoneInfo
import pandas as pd,numpy as np,json,hashlib,gzip,heapq,sys,os,math,shutil
R=Path(Path(os.environ.get("PIGNN_V2G_ROOT", Path(__file__).resolve().parents[2]))); O=R/'19_EV_Fleet_and_Charging_Infrastructure'; W=O/'_work_sessions'; RAW=R/'17_Data_Preprocessing_and_Synchronization'; N=R/'18_Connected_Electrical_Network'; A=R/'18A_Power_Flow_and_Fleet_Capacity_Validation'; B=R/'18B_Full_Year_Electrical_Validation'; T=ZoneInfo('America/Los_Angeles'); U=ZoneInfo('UTC'); SEED=17017; NEV=20000; DAILY=5000; NST=200; PCOUNT=10; NPORT=2000; GRID0=int(pd.Timestamp('2025-01-01T00:00:00Z').timestamp()); GRID1=int(pd.Timestamp('2026-01-01T00:00:00Z').timestamp()); NSLOT=35040; DT=900
O.mkdir(parents=True,exist_ok=True); W.mkdir(exist_ok=True)
def writej(p,x):p.write_text(json.dumps(x,indent=2,default=str),encoding='utf-8')
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def season(m):return 'winter' if m in [12,1,2] else 'spring' if m in [3,4,5] else 'summer' if m in [6,7,8] else 'autumn'
def localize(d,tod):
 n=datetime.combine(d,dtime())+timedelta(seconds=float(tod)); a=n.replace(tzinfo=T,fold=0); back=a.astimezone(U).astimezone(T); shifted=back.replace(tzinfo=None)!=n; amb=(not shifted and n.replace(tzinfo=T,fold=1).utcoffset()!=a.utcoffset()); return (back if shifted else a),bool(shifted or amb)
def alloc(total,w):
 q=np.asarray(w,float); q=total*q/q.sum(); z=np.floor(q).astype(int)
 for i in np.argsort(-(q-z))[:total-z.sum()]:z[i]+=1
 return z
# ACN joint templates; no source user/session IDs are used as vehicle IDs.
a=pd.read_csv(RAW/'Processed_ACN_Sessions.csv',low_memory=False); a['arr']=pd.to_datetime(a.connection_utc,utc=True,errors='coerce'); a['dep']=pd.to_datetime(a.disconnect_utc,utc=True,errors='coerce'); a=a.drop_duplicates('sessionID').dropna(subset=['arr','dep']).copy(); a['dur_s']=(a.dep-a.arr).dt.total_seconds(); a=a[a.dur_s>0].reset_index(drop=True); al=a.arr.dt.tz_convert(T); a['season']=al.dt.month.map(season); a['weekend']=al.dt.weekday>=5; a['hour']=al.dt.hour; a['tod']=al.dt.hour*3600+al.dt.minute*60+al.dt.second+al.dt.microsecond/1e6
q70=a.arr.quantile(.70);q85=a.arr.quantile(.85);a['part']=np.where(a.arr<q70,'train',np.where(a.arr<q85,'validation','test'))
allpool={k:v.index.to_numpy() for k,v in a.groupby(['season','weekend'])}; pool={k:v.index.to_numpy() for k,v in a.groupby(['part','season','weekend','hour'])};
splits=pd.read_csv(RAW/'Proposed_Chronological_Data_Splits.csv'); bounds=[(r['split'],pd.Timestamp(r.start_utc).to_pydatetime(),pd.Timestamp(r.end_utc_exclusive).to_pydatetime()) for _,r in splits.iterrows()]; bounds=[(n,s.astimezone(U),e.astimezone(U)) for n,s,e in bounds]
def target_split(t):
 for n,s,e in bounds:
  if s<=t<e:return n
 return 'warmup' if t<bounds[0][1] else 'outside'
# Candidate native transformers and station placement weights use rating plus annual active-headroom screen.
tr=pd.read_csv(N/'Selected_Network_Transformers.csv'); tf=pd.read_csv(N/'Transformer_Feeder_Mapping.csv'); hh=pd.read_csv(B/'Transformer_Headroom_Time_Series.csv',usecols=['transformer_id','active_headroom_screen_MW']).groupby('transformer_id').active_headroom_screen_MW.min(); tm=tr.merge(tf[['transformer_id','feeder_id']],left_on='id',right_on='transformer_id').merge(hh,left_on='id',right_index=True);tm=tm.drop_duplicates('id').reset_index(drop=True)
if len(tm)!=50:raise RuntimeError('Expected 50 native distribution transformers')
rw=tm.sR.to_numpy(float); hw=np.maximum(0,tm.active_headroom_screen_MW.to_numpy(float)); w=.5*rw/rw.sum()+.5*hw/(hw.sum() or 1); stcount=1+alloc(150,w)
st=[]; stweight=[];sttx=[];stfeed=[];stbus=[];sj=[]
for j,r in tm.iterrows():
 for z in range(stcount[j]):
  i=len(st); sid=f'ST{i+1:03d}'; st.append({'station_id':sid,'transformer_id':r.id,'feeder_id':r.feeder_id,'native_downstream_bus_id':r.nodeLV,'native_bus_nominal_kV':float(r.vmLV),'logical_station_is_synthetic':True,'native_simbench_station':False,'ports':10,'charge_power_limit_kW':72.,'bidirectional_ports_assumed':0,'max_v2g_power_kW_assumed':0.,'transformer_rated_MVA':float(r.sR),'minimum_active_headroom_screen_MW':float(r.active_headroom_screen_MW),'allocation_basis':'minimum 1 per transformer, remaining stations proportional to rating/headroom score'});stweight.append(w[j]/stcount[j]);sttx.append(str(r.id));stfeed.append(str(r.feeder_id));stbus.append(str(r.nodeLV));sj.append(j)
stweight=np.array(stweight);stweight/=stweight.sum();bi=2+alloc(100,stweight)
for i,x in enumerate(st):x['bidirectional_ports_assumed']=int(bi[i]);x['unidirectional_ports_assumed']=10-int(bi[i]);x['max_v2g_power_kW_assumed']=float(bi[i]*6.6)
# 20k registered EVs; exact 5k eligibility; 200 location-aware clusters (one per station).
rng=np.random.default_rng(SEED);home=rng.choice(NST,size=NEV,p=stweight);elig=np.zeros(NEV,bool);elig[rng.choice(NEV,5000,False)]=True;ev=np.array([f'EV{i+1:05d}' for i in range(NEV)]);cl=np.array([f'CL{i+1:03d}' for i in range(NST)])
fleet=pd.DataFrame({'synthetic_ev_id':ev,'battery_capacity_kWh':60.,'initial_session_SOC':.5,'departure_SOC_target':.8,'minimum_SOC':.2,'maximum_SOC':.8,'max_charge_kW':7.2,'max_discharge_kW':6.6,'charge_efficiency':.908,'discharge_efficiency':.90,'V2G_eligible':elig,'daily_grid_discharge_limit_kWh':np.where(elig,10.,0.),'home_station_id':[f'ST{i+1:03d}' for i in home],'home_transformer_id':[sttx[i] for i in home],'home_feeder_id':[stfeed[i] for i in home],'EV_cluster_id':[cl[i] for i in home],'parameter_status':'provisional synthetic assumption; ACN has no measured battery/SOC'})
fleet.to_csv(O/'EV_Fleet_20000.csv',index=False); fleet[['synthetic_ev_id','battery_capacity_kWh','initial_session_SOC','departure_SOC_target','minimum_SOC','maximum_SOC','max_charge_kW','max_discharge_kW','charge_efficiency','discharge_efficiency','parameter_status']].to_csv(O/'EV_Battery_Parameters.csv',index=False);fleet[['synthetic_ev_id','V2G_eligible','daily_grid_discharge_limit_kWh','home_station_id']].to_csv(O/'EV_V2G_Eligibility.csv',index=False)
pd.DataFrame(st).to_csv(O/'Charging_Stations_200.csv',index=False); ports=[]
for i,x in enumerate(st):
 for k in range(10):ports.append({'port_id':f"{x['station_id']}-P{k+1:02d}",'station_id':x['station_id'],'transformer_id':x['transformer_id'],'port_number':k+1,'bidirectional_compatible_assumption':k<int(x['bidirectional_ports_assumed']),'max_charge_kW':7.2,'max_discharge_kW':6.6 if k<int(x['bidirectional_ports_assumed']) else 0.,'status':'compatibility assumed; sensitivity required'})
pd.DataFrame(ports).to_csv(O/'Charging_Port_Configuration.csv',index=False)
pd.DataFrame(st).rename(columns={'native_downstream_bus_id':'native_bus_id'}).to_csv(O/'Station_Bus_Transformer_Mapping.csv',index=False); fleet[['synthetic_ev_id','home_station_id','home_transformer_id','home_feeder_id','EV_cluster_ID' if 'EV_cluster_ID' in fleet else 'EV_cluster_id','V2G_eligible']].to_csv(O/'EV_Station_Assignment.csv',index=False);fleet[['synthetic_ev_id','EV_cluster_id','home_station_id','home_transformer_id','home_feeder_id','V2G_eligible']].to_csv(O/'EV_Cluster_Mapping.csv',index=False)
ci=fleet.groupby('EV_cluster_id',as_index=False).agg(registered_EV_count=('synthetic_ev_id','size'),V2G_eligible_count=('V2G_eligible','sum')).merge(pd.DataFrame(st)[['station_id','transformer_id','feeder_id','native_downstream_bus_id','ports','bidirectional_ports_assumed']],left_on='EV_cluster_id',right_on=pd.DataFrame({'station_id':cl}).station_id);ci.to_csv(O/'EV_Cluster_Inventory_200.csv',index=False)
# Port-count theoretical/empirical occupancy sensitivity, retaining observed duration distribution.
mean_d=float(a.dur_s.mean()/3600); ss=[]
for nport in [1,5,10,20,25,50,100]:
 tp=NST*nport; offered=DAILY*mean_d/(tp*24);ss.append({'ports_per_station':nport,'total_ports':tp,'max_simultaneous_charge_MW':tp*7.2/1000,'theoretical_grid_energy_capacity_kWh_day':tp*7.2*24,'battery_energy_capacity_kWh_day_at_eta_0.908':tp*7.2*24*.908,'registered_EV_per_port':NEV/tp,'mean_duration_occupancy_proxy':offered,'proxy_exceeds_capacity':offered>1,'assumed_bidirectional_ports_at_25pct':round(tp*.25),'max_V2G_MW_at_6.6kW':tp*.25*6.6/1000,'status':'theoretical; central configuration is 10 ports/station'})
pd.DataFrame(ss).to_csv(O/'Charging_Port_Configuration_Sensitivity.csv',index=False)
# Empirical grouped summaries by site, local season, weekend and arrival hour.
rows=[]
for key,g in a.groupby(['siteID','season','weekend','hour']):
 for c,nm,div,unit in [('dur_s','connection_duration',3600,'h'),('kWhDelivered','retrospective_delivered_energy',1,'kWh'),('requested_energy_kwh','user_requested_energy',1,'kWh')]:
  x=pd.to_numeric(g[c],errors='coerce').dropna();rows.append({'site_id':key[0],'season':key[1],'weekend':key[2],'arrival_hour_local':key[3],'variable':nm,'count':len(x),'mean':x.mean()/div,'median':x.median()/div,'p10':x.quantile(.1)/div,'p90':x.quantile(.9)/div,'unit':unit})
pd.DataFrame(rows).to_csv(O/'Historical_ACN_Template_Statistics.csv',index=False)
# Reproducible per-day session generation and capacity-aware port assignment.
W.mkdir(exist_ok=True); checkpoint=O/'Fleet_Construction_Checkpoint.json'; dates=[date(2024,12,31)+timedelta(days=i) for i in range(366)]
completed=set(json.loads(checkpoint.read_text(encoding='utf-8')).get('completed_local_dates',[])) if checkpoint.exists() else set(); evfree=np.full(NEV,-1,dtype=np.int64); portfree=np.full(NPORT,-1,dtype=np.int64)
# Resume prior complete daily partitions without redoing them.
for ds in sorted(completed):
 f=W/f'{ds}.csv.gz'
 if not f.exists():continue
 z=pd.read_csv(f,usecols=['synthetic_ev_id','departure_epoch_s','station_id','port_id','assigned'])
 for r in z.itertuples(index=False):
  if r.assigned:
   evfree[int(r.synthetic_ev_id[2:])-1]=max(evfree[int(r.synthetic_ev_id[2:])-1],int(r.departure_epoch_s)); pi=(int(r.station_id[2:])-1)*10+int(r.port_id[-2:])-1;portfree[pi]=max(portfree[pi],int(r.departure_epoch_s))
# Per-station port heaps: lazy stale entries keep bidirectional/unidirectional pools consistent.
portbi=np.array([(i%10)<int(st[i//10]['bidirectional_ports_assumed']) for i in range(NPORT)]); ah=[[] for _ in range(NST)];uh=[[] for _ in range(NST)];bh=[[] for _ in range(NST)]
for pi in range(NPORT):
 si=pi//10;t=int(portfree[pi]) if portfree[pi]>=0 else -1; item=(t,pi);heapq.heappush(ah[si],item);heapq.heappush((bh if portbi[pi] else uh)[si],item)
bytx={};byfeed={}
for i in range(NST):bytx.setdefault(sttx[i],[]).append(i);byfeed.setdefault(stfeed[i],[]).append(i)
rank=np.argsort(-stweight).tolist();candidates=[]
for i in range(NST):
 q=[i]+[j for j in bytx[sttx[i]] if j!=i]+[j for j in sorted(byfeed[stfeed[i]],key=lambda j:-stweight[j]) if j!=i and j not in bytx[sttx[i]]]+[j for j in rank if j!=i and j not in byfeed[stfeed[i]]];candidates.append(q)
def getport(h,now):
 while h:
  t,p=h[0]
  if t!=portfree[p]:heapq.heappop(h);continue
  if t>now:return None
  return heapq.heappop(h)[1]
def getat(si,now,ve):
 for h in ([bh[si],ah[si]] if ve else [uh[si],ah[si]]):
  p=getport(h,now)
  if p is not None:return p
 return None
def row_for(day,split,sea,weekend,hour,rng):
 p=pool.get((split,sea,weekend,hour))
 fb=False
 if p is None or not len(p):p=pool.get((split,sea,weekend,0));fb=True
 if p is None or not len(p):p=np.flatnonzero(a.part.to_numpy()==split);fb=True
 return int(rng.choice(p)),fb
# Session rows are independently checkpointed by date; availability expands exact overlap later.
for day in dates:
 ds=day.isoformat()
 if ds in completed:continue
 dr=np.random.default_rng(SEED+int(day.strftime('%Y%m%d'))); sea=season(day.month); wk=day.weekday()>=5; warm=day.year!=2025
 cand=allpool.get((sea,wk));
 if cand is None or not len(cand):cand=np.arange(len(a))
 templates=dr.choice(cand,size=DAILY,replace=True);actual=[];starts=[];flags=[];fallback=[];tsplits=[]
 for ci in templates:
  c=a.iloc[int(ci)]; cloc,fl=localize(day,float(c.tod)); target='train' if warm else target_split(cloc.astimezone(U))
  if target not in ['train','validation','test']:target='train' if warm else 'test'
  ti,fb=row_for(day,target,sea,wk,int(c.hour),dr);t=a.iloc[ti];sloc,fl2=localize(day,float(t.tod)); actual.append(ti);starts.append(int(sloc.astimezone(U).timestamp()));flags.append(fl or fl2);fallback.append(fb);tsplits.append(target)
 # exactly 5,000 distinct EVs free at local midnight; no same EV overlapping session.
 day0=int(datetime.combine(day,dtime(),T).astimezone(U).timestamp());available=np.flatnonzero(evfree<=day0)
 if len(available)<DAILY:raise RuntimeError(f'{day}: only {len(available)} unique EVs free at local midnight; 5,000 daily arrivals infeasible without overlaps')
 evi=dr.choice(available,size=DAILY,replace=False);order=np.argsort(starts,kind='stable');actual=np.array(actual)[order];starts=np.array(starts,dtype=np.int64)[order];evi=evi[order];flags=np.array(flags)[order];fallback=np.array(fallback)[order];tsplits=np.array(tsplits)[order];records=[]
 for j,(ti,stt,ei) in enumerate(zip(actual,starts,evi)):
  t=a.iloc[int(ti)];now=int(stt);dur=int(round(float(t.dur_s)));end=now+dur;homei=int(home[ei]);ve=bool(elig[ei]);si=None;pi=None
  for candidate in candidates[homei]:
   pp0=getat(candidate,now,ve)
   if pp0 is not None:si=candidate;pi=pp0;break
  assigned=si is not None;sid=f'ST{si+1:03d}' if assigned else '';pid=f'ST{si+1:03d}-P{pi%10+1:02d}' if assigned else '';compat=bool(portbi[pi]) if assigned else False
  if assigned:
   portfree[pi]=end;item=(end,pi);heapq.heappush(ah[si],item);heapq.heappush((bh if portbi[pi] else uh)[si],item);evfree[ei]=end
  target_batt=18.;target_grid=target_batt/.908;deliverable=7.2*dur/3600;req=float(t.requested_energy_kwh) if pd.notna(t.requested_energy_kwh) else np.nan;deliv=float(t.kWhDelivered) if pd.notna(t.kWhDelivered) else np.nan
  feas='inherently_infeasible_duration' if deliverable+1e-9<target_grid else 'infrastructure_unserved' if not assigned else 'nameplate_time_feasible_assumed_SOC';conf=bool(np.isfinite(req) and req<target_grid)
  locstart=datetime.fromtimestamp(now,U).astimezone(T);dsp='warmup' if warm else target_split(datetime.fromtimestamp(now,U));dep_split=target_split(datetime.fromtimestamp(end,U));cross=bool(not warm and dep_split not in (dsp,'outside','warmup') and end<GRID1)
  records.append({'session_id':f'S{day.strftime("%Y%m%d")}-{j+1:05d}','synthetic_ev_id':ev[ei],'arrival_local':locstart.isoformat(),'arrival_utc':datetime.fromtimestamp(now,U).isoformat(),'departure_utc':datetime.fromtimestamp(end,U).isoformat(),'departure_epoch_s':end,'connection_duration_hours':dur/3600,'historical_template_id':t.sessionID,'historical_template_split':t.part,'template_site_id':t.siteID,'template_station_id':t.stationID,'template_delivered_energy_kWh_retrospective':deliv,'template_requested_energy_kWh':req,'template_energy_basis':'user-requested' if np.isfinite(req) else 'retrospective-delivered-proxy-not-future-input','requested_energy_known_to_model':req if np.isfinite(req) else np.nan,'SOC_target_grid_energy_requirement_kWh':target_grid,'SOC_target_battery_energy_requirement_kWh':target_batt,'initial_SOC_assumption':.5,'departure_SOC_target_assumption':.8,'battery_capacity_kWh':60.,'EV_V2G_eligible':ve,'station_id':sid,'port_id':pid,'transformer_id':sttx[si] if assigned else '','feeder_id':stfeed[si] if assigned else '','EV_cluster_id':f'CL{homei+1:03d}','bidirectional_port_compatible':compat,'assigned':assigned,'unserved_reason':'' if assigned else 'no port free for full original connection interval','target_data_split':'warmup' if warm else dsp,'historical_template_fallback':bool(fallback[j]),'source_template_duration_hours':float(t.dur_s)/3600,'arrival_DST_ambiguous_or_shifted':bool(flags[j]),'is_warmup':warm,'crosses_target_split_boundary':cross,'departure_SOC_feasibility_class':feas,'departure_SOC_shortfall_kWh_at_nameplate':max(0,target_grid-deliverable),'requested_energy_SOC_conflict':conf,'dispatch_status':'not dispatched; connection availability only'})
 pd.DataFrame(records).to_csv(W/f'{ds}.csv.gz',index=False,compression='gzip');completed.add(ds);(O/'Fleet_Construction_Checkpoint.json').write_text(json.dumps({'completed_local_dates':sorted(completed),'target_dates':len(dates),'seed':SEED,'status':'daily session partitions checkpointed; processing resumable'},indent=2))
 if len(completed)%7==0 or len(completed)==len(dates):print(f'Built {len(completed)}/{len(dates)} days; latest assigned {sum(x["assigned"] for x in records)}/5000',flush=True)
# Consolidate date partitions to the requested flat CSV (daily partitions retained as reproducibility sources).
flat=O/'Synthetic_EV_Sessions_2025.csv';first=True
with open(flat,'wb') as out:
 for day in dates:
  f=W/f'{day.isoformat()}.csv.gz'
  with gzip.open(f,'rb') as src:
   head=src.readline()
   if first:out.write(head);first=False
   shutil.copyfileobj(src,out,1024*1024)
# Source-to-synthetic mapping proves each empirical template belongs to a single leakage partition.
ses=pd.read_csv(flat,low_memory=False); tmap=a[['sessionID','arr','dep','siteID','stationID','season','weekend','hour','part','dur_s','kWhDelivered','requested_energy_kwh']].copy();reuse=ses.groupby(['historical_template_id','target_data_split']).size().unstack(fill_value=0);tpl=tmap.merge(reuse,left_on='sessionID',right_index=True,how='left')
for c in ['train','validation','test','warmup']:
 if c not in tpl:tpl[c]=0
tpl['total_synthetic_reuse']=tpl[['train','validation','test','warmup']].sum(axis=1);tpl['target_split_leakage']=((tpl[['train','validation','test']]>0).sum(axis=1)>1);tpl.to_csv(O/'EV_Session_Template_Mapping.csv',index=False)
# Daily, split, unserved, and SOC feasibility records. No observed template energy is exposed as known input.
ses['arrival_utc_dt']=pd.to_datetime(ses.arrival_utc,utc=True);ses['arrival_local_date']=ses.arrival_utc_dt.dt.tz_convert(T).dt.date
ses[['session_id','synthetic_ev_id','historical_template_id','arrival_utc','departure_utc','connection_duration_hours','assigned','station_id','port_id','transformer_id','EV_V2G_eligible','bidirectional_port_compatible','SOC_target_grid_energy_requirement_kWh','departure_SOC_shortfall_kWh_at_nameplate','departure_SOC_feasibility_class','requested_energy_known_to_model','template_delivered_energy_kWh_retrospective','requested_energy_SOC_conflict','is_warmup','target_data_split','crosses_target_split_boundary']].to_csv(O/'Departure_SOC_Feasibility_Audit.csv',index=False);ses.loc[~ses.assigned].to_csv(O/'Unserved_and_Queued_Sessions.csv',index=False)


