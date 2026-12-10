from __future__ import annotations
import os
import json,os,subprocess,sys,time
from pathlib import Path
import psutil
ROOT=Path(Path(os.environ.get("PIGNN_V2G_ROOT", Path(__file__).resolve().parents[2])));OUT=ROOT/'30_Final_Experiments';RUN=OUT/'Point25_6_Ablation_Runs'/'A1_NO_PROJECTION'
PY=ROOT/'24A_Configuration_Lock_and_Software_Readiness'/'.venv'/'Scripts'/'python.exe'
WORKER=OUT/'run_point25_6_ablation.py';AUDIT=OUT/'verify_a1_no_projection.py';FINAL=OUT/'finalize_a1_results.py'
MAN=ROOT/'20_Dynamic_Heterogeneous_Graph'/'Graph_Window_Manifest.csv';LOCK=OUT/'Point25_6_A1_Supervisor.lock';STATUS=RUN/'A1_Supervisor_Status.json';LOG=RUN/'A1_Supervisor.log'
THRESHOLD=2.30
def dates():
 import pandas as pd
 m=pd.read_csv(MAN);q=m[(m.split=='test')&m.candidate_usable_window.astype(str).str.lower().isin(['true','1'])]
 if len(q)!=53 or q.date_utc.duplicated().any():raise RuntimeError('Frozen test split manifest mismatch')
 return q.sort_values('date_utc').date_utc.astype(str).tolist()
def active():
 out=[]
 for p in psutil.process_iter(['pid','cmdline']):
  try:
   if p.pid==os.getpid():continue
   c=' '.join(p.info.get('cmdline') or [])
   if str(WORKER) in c or str(Path(__file__)) in c:out.append((p.pid,c))
  except (psutil.NoSuchProcess,psutil.AccessDenied):pass
 return out
def main():
 OUT.mkdir(exist_ok=True);RUN.mkdir(parents=True,exist_ok=True)
 try:fd=os.open(LOCK,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
 except FileExistsError:raise RuntimeError('A1 supervisor lock already exists; refusing duplicate worker')
 try:
  if active():raise RuntimeError(f'Duplicate A1 process exists: {active()}')
  all_dates=dates();done={p.stem.removeprefix('A1_Audit_') for p in RUN.glob('A1_Audit_*.json')}
  st={'status':'RUNNING','split':'frozen_test','mode':'A1_NO_PROJECTION','dates_total':53,'completed_dates':sorted(done),'ram_launch_threshold_GiB':THRESHOLD,'model_checkpoint_unchanged':True,'max_retries_per_window':2}
  retries={}
  while len(done)<53:
   if active():raise RuntimeError(f'Duplicate A1 process detected: {active()}')
   day=next(x for x in all_dates if x not in done);deadline=time.monotonic()+1800;ram=psutil.virtual_memory().available/2**30
   while ram<THRESHOLD:
    st.update(status='WAITING_FOR_SYSTEM_RAM',next_date=day,available_ram_GiB=ram,completed_count=len(done),required_launch_ram_GiB=THRESHOLD);STATUS.write_text(json.dumps(st,indent=2),encoding='utf-8')
    if time.monotonic()>=deadline:
     st.update(status='PAUSED_FOR_SYSTEM_RAM');STATUS.write_text(json.dumps(st,indent=2),encoding='utf-8');print(f'PAUSED_FOR_SYSTEM_RAM date={day} available={ram:.3f} required={THRESHOLD:.2f}',flush=True);return
    time.sleep(15);ram=psutil.virtual_memory().available/2**30
   st.update(status='RUNNING',current_date=day,available_ram_GiB=ram,completed_count=len(done));STATUS.write_text(json.dumps(st,indent=2),encoding='utf-8')
   cmd=[str(PY),str(WORKER),'--mode','A1_NO_PROJECTION','--date',day,'--device','cuda:0']
   with LOG.open('a',encoding='utf-8') as f: proc=subprocess.run(cmd,cwd=str(OUT),stdout=f,stderr=subprocess.STDOUT)
   if proc.returncode==0:
    audit=subprocess.run([str(PY),str(AUDIT),day],cwd=str(OUT),capture_output=True,text=True)
    if audit.returncode==0:done.add(day);retries.pop(day,None)
    else:(RUN/f'error_{day}.txt').write_text(audit.stdout+'\n'+audit.stderr,encoding='utf-8')
   if day not in done:
    retries[day]=retries.get(day,0)+1
    if retries[day]>2:
     st.update(status='INTERRUPTED_RESUMABLE',next_date=day,completed_count=len(done),error='worker or audit failed after two retries');STATUS.write_text(json.dumps(st,indent=2),encoding='utf-8');return
   st.update(status='RUNNING',completed_dates=sorted(done),completed_count=len(done),next_date=None if len(done)==53 else next(x for x in all_dates if x not in done),last_worker_exit=proc.returncode)
   STATUS.write_text(json.dumps(st,indent=2),encoding='utf-8');subprocess.run([str(PY),str(FINAL)],cwd=str(OUT),check=True,capture_output=True,text=True)
   print(f'A1_WINDOW_COMPLETE {day} {len(done)}/53 available_ram={psutil.virtual_memory().available/2**30:.3f}GiB',flush=True)
  st.update(status='COMPLETE_53_RAW_NO_PROJECTION_COUNTERFACTUAL_WINDOWS',completed_dates=sorted(done),completed_count=53,next_date=None);STATUS.write_text(json.dumps(st,indent=2),encoding='utf-8')
 finally:
  try:LOCK.unlink()
  except FileNotFoundError:pass
if __name__=='__main__':main()
