"""RAM-gated, one-validation-window-per-worker continuation supervisor."""
from __future__ import annotations
import os
import argparse,json,os,subprocess,sys,time
from pathlib import Path
import psutil

ROOT=Path((os.environ.get("PIGNN_V2G_ROOT", Path(__file__).resolve().parents[2]))); OUT=ROOT/"28_Model_Validation"
TRAIN=ROOT/"27_Temporal_Training"; PY=Path(sys.executable)
WORKER=Path(__file__).resolve().with_name("validate_temporal_pignn.py"); FINALIZER=Path(__file__).resolve().with_name("finalize_validation.py")
STATUS=OUT/"Validation_Execution_Status.json"; LOG=OUT/"Validation_Execution.log"
SUPLOG=OUT/"Validation_Supervisor.log"; SUPERR=OUT/"Validation_Supervisor.stderr.log"

def dates():
    import pandas as pd
    m=pd.read_csv(ROOT/"20_Dynamic_Heterogeneous_Graph"/"Graph_Window_Manifest.csv")
    q=m[(m.split=="validation")&m.candidate_usable_window.astype(str).str.lower().isin(["true","1"])]
    if q.date_utc.duplicated().any() or len(q)!=44:raise RuntimeError(f"Expected 44 unique usable validation windows; found {len(q)}")
    return q.sort_values("date_utc").date_utc.astype(str).tolist()

def active():
    found=[]
    for p in psutil.process_iter(["pid","cmdline"]):
        try:
            if p.info["pid"]==os.getpid():continue
            cmd=" ".join(p.info.get("cmdline") or [])
            if str(WORKER) in cmd:found.append((p.pid,cmd))
        except (psutil.NoSuchProcess,psutil.AccessDenied):pass
    return found

def status_write(d):
    tmp=STATUS.with_suffix(".json.tmp");tmp.write_text(json.dumps(d,indent=2),encoding="utf-8");os.replace(tmp,STATUS)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--min-available-ram-gib",type=float,default=2.30);ap.add_argument("--max-ram-wait-seconds",type=int,default=1800);ap.add_argument("--ram-poll-seconds",type=int,default=15);ap.add_argument("--max-retries-per-window",type=int,default=2);ap.add_argument("--device",default="cuda:0");a=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);all_dates=dates();retry_for=None;retries=0
    while True:
        if active():raise RuntimeError(f"Refusing duplicate validation worker: {active()}")
        st=json.loads(STATUS.read_text(encoding="utf-8")) if STATUS.exists() else {"status":"VALIDATION_NOT_STARTED","completed_validation_windows":[],"frozen_test_accessed":False}
        done=st.get("completed_validation_windows",[])
        if len(done)>=44:
            st.update(status="VALIDATION_COMPLETE_44_WINDOWS",completed_validation_windows_count=44,validation_intervals_completed=4224,frozen_test_accessed=False)
            status_write(st)
            subprocess.run([str(PY),str(FINALIZER)],cwd=str(OUT),check=True,timeout=600)
            print("VALIDATION_COMPLETE windows=44 intervals=4224 frozen_test_accessed=false",flush=True);return
        date=next((d for d in all_dates if f"UTC_{d}" not in done),None)
        if date is None:raise RuntimeError("Validation status dates cannot be reconciled with manifest")
        wid=f"UTC_{date}"
        if retry_for!=wid:retry_for=wid;retries=0
        deadline=time.monotonic()+a.max_ram_wait_seconds
        while True:
            ram=psutil.virtual_memory().available/2**30
            if ram>=a.min_available_ram_gib:break
            remain=max(0,int(deadline-time.monotonic()))
            st.update(status="WAITING_FOR_SYSTEM_RAM",next_window_id=wid,completed_validation_windows=done,
                      measured_available_ram_gib=ram,required_prelaunch_ram_gib=a.min_available_ram_gib,
                      ram_wait_remaining_seconds=remain,frozen_test_accessed=False)
            status_write(st);print(f"WAIT_RAM date={date} available={ram:.3f} required={a.min_available_ram_gib:.3f} remain_s={remain}",flush=True)
            if remain<=0:
                st.update(status="PAUSED_FOR_SYSTEM_RAM",next_window_id=wid);status_write(st);return
            time.sleep(min(a.ram_poll_seconds,remain))
        if active():raise RuntimeError("Validation worker appeared before launch")
        st.update(status="VALIDATION_IN_PROGRESS",next_window_id=wid,active_window_id=wid,
                  active_window_ordinal=len(done)+1,prelaunch_available_ram_gib=ram,
                  required_prelaunch_ram_gib=a.min_available_ram_gib,frozen_test_accessed=False)
        status_write(st);print(f"VALIDATION_WORKER_START window={len(done)+1}/44 date={date} ram={ram:.3f}",flush=True)
        start=LOG.stat().st_size if LOG.exists() else 0
        with LOG.open("a",encoding="utf-8") as f:
            p=subprocess.Popen([str(PY),str(WORKER),"--date",date,"--device",a.device],cwd=str(OUT),stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0));pid=p.pid;code=p.wait()
        if code:
            try:
                with LOG.open("rb") as f:f.seek(start);tail=f.read().decode("utf-8",errors="replace")
            except OSError:tail=""
            memory_failure=("RAM guard" in tail or "Memory guard" in tail or "out of memory" in tail.lower())
            if memory_failure and retries<a.max_retries_per_window:
                retries+=1;st=json.loads(STATUS.read_text(encoding="utf-8"));st.update(status="VALIDATION_RETRY_PENDING",next_window_id=wid,last_worker_pid=pid,memory_retry=retries);status_write(st)
                print(f"VALIDATION_MEMORY_RETRY {retries}/{a.max_retries_per_window} date={date}",flush=True);continue
            st=json.loads(STATUS.read_text(encoding="utf-8"));st.update(status="VALIDATION_INTERRUPTED_RESUMABLE",next_window_id=wid,last_worker_pid=pid,last_worker_exit_code=code,memory_failure=memory_failure);status_write(st);return
        st=json.loads(STATUS.read_text(encoding="utf-8"));done=st.get("completed_validation_windows",[])
        print(f"VALIDATION_WORKER_COMPLETE date={date} completed={len(done)}/44 ram_after={psutil.virtual_memory().available/2**30:.3f}",flush=True)

if __name__=="__main__":main()
