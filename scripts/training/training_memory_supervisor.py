"""Single-window worker supervisor; checkpoints, verifies, and recycles workers.

Starts no more than one training worker at a time and never bypasses the
trainer's RAM guard. A worker process handles exactly one complete daily window.
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time, csv
from pathlib import Path
import psutil

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("PIGNN_V2G_ROOT", HERE.parents[1]))
os.environ.setdefault("PIGNN_V2G_ROOT", str(ROOT))
PY=Path(sys.executable)
TRAINER=HERE/"train_generalized_temporal_pignn.py"
OUT=ROOT/"27_Temporal_Training"
STATUS=OUT/"Training_Execution_Status.json"
CHECKPOINT=OUT/"Generalized_Training_Checkpoint.pt"
CONFIG=ROOT/"configs"/"Technical_Development_Configuration.json"
LOG=OUT/"Training_Continuation_23F.log"

VERIFY_CODE=r'''
import torch,hashlib,json,sys
from pathlib import Path
cp=Path(sys.argv[1]); cfg=Path(sys.argv[2]); latest=Path(sys.argv[3]); x=torch.load(cp,map_location="cpu",weights_only=False); y=torch.load(latest,map_location="cpu",weights_only=False)
mx=x.get("model_state_dict",{}); my=y.get("model_state_dict",{})
same=set(mx)==set(my) and all(torch.equal(mx[k],my[k]) for k in mx)
print(json.dumps({"ids":x.get("completed_window_ids",[]),"last":x.get("last_window_id"),
"model":bool(x.get("model_state_dict")),"optimizer":bool(x.get("optimizer_state_dict")),
"optimizer_entries":len(x.get("optimizer_state_dict",{}).get("state",{})),
"history":len(x.get("training_loss_history",[])),
"python_rng":x.get("python_rng_state") is not None,"numpy_rng":x.get("numpy_rng_state") is not None,
"torch_rng":x.get("torch_rng_state") is not None,"cuda_rng":x.get("cuda_rng_states") is not None,
"config_match":x.get("configuration_sha256")==hashlib.sha256(cfg.read_bytes()).hexdigest(),"latest_model_match":same,
"sha256":hashlib.sha256(cp.read_bytes()).hexdigest()},default=str))
'''

def usable_dates():
    import pandas as pd
    manifest=pd.read_csv(ROOT/"20_Dynamic_Heterogeneous_Graph"/"Graph_Window_Manifest.csv")
    usable=manifest[(manifest.split=="train") & manifest.candidate_usable_window.astype(str).str.lower().isin(["true","1"])]
    if usable.date_utc.duplicated().any():raise RuntimeError("Duplicate permitted training date in manifest")
    return usable.sort_values("date_utc").date_utc.astype(str).tolist()

def verify_checkpoint():
    latest=OUT/"Latest_Model_Checkpoint.pt"
    r=subprocess.run([str(PY),"-c",VERIFY_CODE,str(CHECKPOINT),str(CONFIG),str(latest)],capture_output=True,text=True,timeout=180)
    if r.returncode:raise RuntimeError("Checkpoint verification failed: "+r.stderr[-2000:])
    v=json.loads(r.stdout.strip().splitlines()[-1]);status=json.loads(STATUS.read_text(encoding="utf-8"))
    if not(v["model"] and v["optimizer"] and v["latest_model_match"] and v["config_match"] and v["python_rng"] and v["numpy_rng"] and v["torch_rng"] and v["cuda_rng"]):
        raise RuntimeError("Checkpoint is missing required state or configuration consistency")
    if v["ids"]!=status.get("completed_window_ids",[]):raise RuntimeError("Checkpoint and status window IDs differ")
    return v,status

def append_exit_memory(window_id,worker_pid,ram_before,ram_after,peak_rss,completed,checkpoint_hash):
    path=OUT/"Window_Memory_Usage.csv"
    rows=[]
    if path.exists():
        with path.open(newline="",encoding="utf-8") as f: rows=list(csv.DictReader(f))
    extra={"measurement_phase":"supervisor_after_process_exit","ram_available_prelaunch_gib":f"{ram_before:.6f}",
           "ram_available_after_process_exit_gib":f"{ram_after:.6f}","worker_process_peak_rss_gib":f"{peak_rss:.6f}"}
    row={"window_id":window_id,"worker_pid":worker_pid,"completed":str(bool(completed)),"checkpoint_window_count":"","checkpoint_sha256":checkpoint_hash,**extra}
    fields=list(dict.fromkeys([*(rows[0].keys() if rows else []),*row.keys()]))
    tmp=path.with_suffix(".csv.tmp")
    with tmp.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows);w.writerow(row)
    os.replace(tmp,path)

def active_workers():
    found=[]
    for p in psutil.process_iter(["pid","name","cmdline"]):
        try:
            if p.info["pid"]==os.getpid():continue
            cmd=" ".join(p.info.get("cmdline") or [])
            if "train_generalized_temporal_pignn.py" in cmd and ("--date" in cmd or "--all-training" in cmd):found.append((p.info["pid"],cmd))
        except (psutil.NoSuchProcess,psutil.AccessDenied):pass
    return found

def write_status(current,**updates):
    current.update(updates);tmp=STATUS.with_suffix(".json.tmp");tmp.write_text(json.dumps(current,indent=2),encoding="utf-8");os.replace(tmp,STATUS)

def wait_for_ram(required_gib, max_wait_seconds, poll_seconds, status, expected, checkpoint_hash):
    """Wait for the unchanged safety gate, but stop after a bounded interval."""
    deadline=time.monotonic()+max_wait_seconds
    while True:
        ram=psutil.virtual_memory().available/2**30
        if ram>=required_gib:return ram
        remaining=max(0,int(deadline-time.monotonic()))
        write_status(status,status="WAITING_FOR_SYSTEM_RAM",completed_full_training_windows=len(status.get("completed_window_ids",[])),
                     next_window_id=expected,measured_available_ram_gib=ram,required_prelaunch_ram_gib=required_gib,
                     checkpoint_sha256=checkpoint_hash,validation_accessed=False,frozen_test_accessed=False,
                     ram_wait_deadline_seconds=remaining)
        print(f"WAIT_FOR_RAM available_gib={ram:.3f} required_gib={required_gib:.3f} next={expected} remaining_s={remaining}",flush=True)
        if remaining<=0:
            write_status(status,status="PAUSED_FOR_SYSTEM_RAM",completed_full_training_windows=len(status.get("completed_window_ids",[])),
                         next_window_id=expected,measured_available_ram_gib=ram,required_prelaunch_ram_gib=required_gib,
                         checkpoint_sha256=checkpoint_hash,validation_accessed=False,frozen_test_accessed=False)
            return None
        time.sleep(min(poll_seconds,remaining))

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--max-windows-per-worker",type=int,default=1);ap.add_argument("--min-available-ram-gib",type=float,default=2.30);ap.add_argument("--device",default="cuda:0");ap.add_argument("--max-ram-wait-seconds",type=int,default=1800);ap.add_argument("--ram-poll-seconds",type=int,default=15);ap.add_argument("--max-memory-retries-per-window",type=int,default=2);a=ap.parse_args()
    if a.max_windows_per_worker!=1:raise SystemExit("This recovery run requires exactly one window per worker")
    dates=usable_dates()
    current_retry_window=None;memory_retries=0
    while True:
        prior=active_workers()
        if prior:raise RuntimeError(f"Refusing duplicate training worker(s): {prior}")
        v,status=verify_checkpoint();ids=v["ids"];completed=len(ids)
        if completed>=len(dates):
            write_status(status,status="FULL_TRAINING_EPOCH_COMPLETE_VALIDATION_PENDING",completed_full_training_windows=completed,complete_epoch=True)
            print("TRAINING_WINDOWS_COMPLETE validation remains pending",flush=True);return
        expected=f"UTC_{dates[completed]}"
        if completed and ids[-1]!=f"UTC_{dates[completed-1]}":raise RuntimeError("Completed windows are not the chronological prefix of permitted training dates")
        if current_retry_window!=expected:current_retry_window=expected;memory_retries=0
        ram=wait_for_ram(a.min_available_ram_gib,a.max_ram_wait_seconds,a.ram_poll_seconds,status,expected,v["sha256"])
        if ram is None:
            print(f"SAFE_STOP bounded_ram_wait_exhausted next={expected}",flush=True);return
        date=dates[completed];window_number=completed+1
        write_status(status,status="FULL_TRAINING_WINDOWS_IN_PROGRESS",completed_full_training_windows=completed,
                     next_window_id=expected,active_window_id=expected,active_window_ordinal=window_number,
                     worker_window_limit=1,supervisor_pid=os.getpid(),checkpoint_sha256=v["sha256"],
                     prelaunch_available_ram_gib=ram,validation_accessed=False,frozen_test_accessed=False)
        # The RAM check is repeated here immediately before child creation.
        ram=psutil.virtual_memory().available/2**30
        if ram<a.min_available_ram_gib:
            ram=wait_for_ram(a.min_available_ram_gib,a.max_ram_wait_seconds,a.ram_poll_seconds,status,expected,v["sha256"])
            if ram is None:print(f"SAFE_STOP bounded_ram_wait_exhausted next={expected}",flush=True);return
        if active_workers():raise RuntimeError("Another worker appeared before launch; refusing concurrency")
        cmd=[str(PY),str(TRAINER),"--date",date,"--length","96","--start","0","--device",a.device]
        print(f"WORKER_START window={window_number}/246 date={date} ram_available_gib={ram:.3f}",flush=True)
        worker_log_start=LOG.stat().st_size if LOG.exists() else 0
        with LOG.open("a",encoding="utf-8") as log:
            proc=subprocess.Popen(cmd,cwd=str(HERE),stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            worker_pid=proc.pid
            code=proc.wait()
        after_ram=psutil.virtual_memory().available/2**30
        if code:
            v2,s2=verify_checkpoint()
            # Failed/incomplete window is intentionally absent from checkpoint IDs.
            try:
                with LOG.open("rb") as lf:lf.seek(worker_log_start);worker_excerpt=lf.read().decode("utf-8",errors="replace")
            except OSError:worker_excerpt=""
            is_memory_failure=("RAM guard" in worker_excerpt or "Memory guard" in worker_excerpt or "out of memory" in worker_excerpt.lower())
            write_status(s2,status="INTERRUPTED_RESUMABLE",completed_full_training_windows=len(v2["ids"]),
                         next_window_id=expected,last_worker_exit_code=code,available_ram_after_worker_gib=after_ram,
                         checkpoint_sha256=v2["sha256"],validation_accessed=False,frozen_test_accessed=False,
                         last_worker_failure_class="MEMORY_GUARD" if is_memory_failure else "NON_MEMORY_FAILURE",
                         memory_retries_for_window=memory_retries)
            if is_memory_failure and memory_retries<a.max_memory_retries_per_window:
                memory_retries+=1
                print(f"MEMORY_RETRY {memory_retries}/{a.max_memory_retries_per_window} window={expected}; checkpoint remains at {len(v2['ids'])}",flush=True)
                status=json.loads(STATUS.read_text(encoding="utf-8"))
                # Continue to the loop's bounded RAM gate; the unfinished date
                # remains the next window and is never added to checkpoint IDs.
                continue
            print(f"SAFE_STOP worker_exit={code}; memory_failure={is_memory_failure}; retries={memory_retries}; last_checkpoint_windows={len(v2['ids'])}; next={expected}; ram={after_ram:.3f}GiB",flush=True);return
        v2,s2=verify_checkpoint()
        if len(v2["ids"])!=completed+1 or v2["ids"][-1]!=expected:
            raise RuntimeError(f"Worker exit succeeded but checkpoint did not advance exactly one window: {v2['ids'][-3:]}")
        row=s2.get("latest_run",{})
        if row.get("status")!="PASS_TEMPORAL_TRAINING_PILOT" or not row.get("objective_values_finite") or not row.get("gradient_norm",0)>0 or not row.get("parameter_update_l2_norm",0)>0:
            raise RuntimeError(f"Window {expected} lacks verified finite data gradients and parameter update")
        append_exit_memory(expected,worker_pid,ram,after_ram,row.get("peak_process_rss_gib",0),True,v2["sha256"])
        print(f"WORKER_COMPLETE window={window_number}/246 date={date} gradient={row['gradient_norm']:.8g} update={row['parameter_update_l2_norm']:.8g} ram_after_gib={after_ram:.3f} checkpoint_sha256={v2['sha256']}",flush=True)
        time.sleep(1.0)

if __name__=="__main__":main()
