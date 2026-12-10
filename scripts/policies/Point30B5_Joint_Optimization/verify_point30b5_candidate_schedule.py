import os
"""Compare persisted B5 schedule with B4 without importing numeric frameworks."""
import csv,gzip,json,hashlib
from pathlib import Path
ROOT=Path((os.environ.get("PIGNN_V2G_ROOT", Path(__file__).resolve().parents[3])))
OUT=ROOT/"36_Final_Table_Based_Model"/"02_Optimization"/"Point30B5_Joint_Optimization"
P4=ROOT/"36_Final_Table_Based_Model"/"02_Optimization"/"Point30B4_Peak_and_Environmental"
DATE="2025-09-22"; DT=.25
SRC=P4/f"Point30B4_PeakAware_Dispatch_{DATE}.csv.gz"
DST=OUT/f"Point30B5_Joint_Dispatch_CorrectedUnits_{DATE}.csv.gz"
def sha(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
 return h.hexdigest()
def n(x):return float(x or 0.)
def scan(path):
 agg=[0.]*96; charge=[0.]*96;dis=[0.]*96; sess={};rows=0;keys=set();timestamps={}
 with gzip.open(path,"rt",newline="",encoding="utf-8") as f:
  for r in csv.DictReader(f):
   rows+=1;k=int(r["interval_index"]);sid=r["session_id"];key=(sid,k)
   if key in keys:raise ValueError(f"duplicate session-interval {key}")
   keys.add(key);ch=n(r["charge_grid_kWh"]);d=n(r["discharge_grid_kWh"])
   charge[k]+=ch;dis[k]+=d;agg[k]+=ch-d
   x=sess.setdefault(sid,[0.,0.]);x[0]+=ch;x[1]+=d
   timestamps.setdefault(k,r.get("timestamp_utc",r.get("date_utc","")))
 return rows,keys,agg,charge,dis,sess,timestamps
def main():
 a=scan(SRC);b=scan(DST)
 if a[0]!=b[0] or a[1]!=b[1]:raise ValueError("session-interval population/order differs")
 if set(a[5])!=set(b[5]):raise ValueError("session population differs")
 if any(abs(a[5][s][0]-b[5][s][0])>1e-6 or abs(a[5][s][1]-b[5][s][1])>1e-7 for s in a[5]):raise ValueError("per-session delivered energy changed")
 details=[];changed=[]
 for k in range(96):
  delta=b[4][k]-a[4][k]
  netdelta=b[2][k]-a[2][k]
  ischanged=abs(netdelta)>1e-7
  if ischanged:changed.append(k)
  details.append({"interval_index":k,"Point30B4_net_EV_energy_kWh":a[2][k],"Point30B5_net_EV_energy_kWh":b[2][k],"net_EV_energy_delta_kWh":netdelta,"Point30B4_charge_kWh":a[3][k],"Point30B5_charge_kWh":b[3][k],"Point30B4_discharge_kWh":a[4][k],"Point30B5_discharge_kWh":b[4][k],"schedule_changed":ischanged,"native_AC_status":"reused B4 if unchanged; changed interval AC pending" if not ischanged else "requires new native AC"})
 expected=[58,59,60,61,84]
 if changed!=expected:raise ValueError(f"changed intervals differ from expected: {changed}")
 # All exogenous network conditions are inherited unchanged from the saved B4
 # native profile; only EV schedule injection changes in those five intervals.
 profile=list(csv.DictReader(open(P4/"Point30B4_Native_AC_96_Interval_Profile.csv",newline="",encoding="utf-8-sig")))
 if len(profile)!=96 or [int(x["interval_index"]) for x in profile]!=list(range(96)):raise ValueError("B4 native profile is not a complete ordered 96-interval profile")
 with open(OUT/"Point30B5_Changed_Interval_Verification.csv","w",newline="",encoding="utf-8") as f:
  w=csv.DictWriter(f,fieldnames=list(details[0]));w.writeheader();w.writerows(details)
 report={"status":"SCHEDULE_DIFF_VERIFIED_NATIVE_AC_PENDING","B4_rows":a[0],"B5_rows":b[0],"unique_session_interval_keys":len(b[1]),"session_population":len(b[5]),"changed_intervals":changed,"all_unchanged_interval_EV_injections_equal":all(abs(a[2][k]-b[2][k])<=1e-7 for k in range(96) if k not in changed),"per_session_charge_energy_preserved":True,"per_session_discharge_energy_preserved":True,"total_charge_kWh_delta":sum(b[3])-sum(a[3]),"total_discharge_kWh_delta":sum(b[4])-sum(a[4]),"unchanged_native_profile_intervals_reusable":91,"native_profile_rows":len(profile),"exogenous_network_inputs":"same saved Point30B4 SimBench profile/topology/mapping; no EV-independent network inputs edited","B4_schedule_sha256":sha(SRC),"B5_schedule_sha256":sha(DST),"native_AC_new_intervals_pending":changed}
 (OUT/"Point30B5_Candidate_Schedule_Verification.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
 print(json.dumps(report,indent=2))
if __name__=="__main__":main()
