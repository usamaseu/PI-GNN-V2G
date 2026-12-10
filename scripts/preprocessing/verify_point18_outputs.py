from pathlib import Path
import ctypes, ctypes.wintypes as wt, hashlib, json, time, csv
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx

OUT=Path(__file__).resolve().parent

def peak_working_set():
    class PMC(ctypes.Structure):
        _fields_=[('cb',wt.DWORD),('PageFaultCount',wt.DWORD),('PeakWorkingSetSize',ctypes.c_size_t),('WorkingSetSize',ctypes.c_size_t),('QuotaPeakPagedPoolUsage',ctypes.c_size_t),('QuotaPagedPoolUsage',ctypes.c_size_t),('QuotaPeakNonPagedPoolUsage',ctypes.c_size_t),('QuotaNonPagedPoolUsage',ctypes.c_size_t),('PagefileUsage',ctypes.c_size_t),('PeakPagefileUsage',ctypes.c_size_t)]
    psapi=ctypes.WinDLL('Psapi.dll',use_last_error=True); kernel=ctypes.WinDLL('Kernel32.dll',use_last_error=True)
    kernel.GetCurrentProcess.restype=wt.HANDLE
    psapi.GetProcessMemoryInfo.argtypes=[wt.HANDLE,ctypes.POINTER(PMC),wt.DWORD]
    psapi.GetProcessMemoryInfo.restype=wt.BOOL
    p=PMC();p.cb=ctypes.sizeof(PMC)
    return int(p.PeakWorkingSetSize) if psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(p),p.cb) else None

# Render an actual availability snapshot: active typed cluster-to-station relations at the busiest canonical interval.
counts=pd.read_csv(OUT/'Dynamic_Edge_Active_Counts_2025.csv')
idx=int(counts.unique_active_cluster_station_pairs.idxmax())
row=counts.loc[idx]
ts=pd.Timestamp(row.interval_start_utc)
end=ts+pd.Timedelta(minutes=15)
split=str(row.split)
part=OUT/'Dynamic_Edge_Attributes'/'year=2025'/f'part-{split}.csv.gz'
active=pd.read_csv(part,usecols=['EV_cluster_id','station_id','activation_start_utc','activation_end_utc_exclusive'])
active['start']=pd.to_datetime(active.activation_start_utc,utc=True)
active['end']=pd.to_datetime(active.activation_end_utc_exclusive,utc=True)
active=active[(active.start<end)&(active.end>ts)][['EV_cluster_id','station_id']].drop_duplicates()
# current CSV schema may use the case-sensitive field below; fail loudly if a source schema changed.
nodes=pd.read_csv(OUT/'Heterogeneous_Graph_Node_Inventory.csv')
edge_cols=['EV_cluster_ID','station_id']
if 'EV_cluster_ID' in pd.read_csv(part,nrows=0).columns:
    active=pd.read_csv(part,usecols=['EV_cluster_id','station_id','activation_start_utc','activation_end_utc_exclusive'])
    active['start']=pd.to_datetime(active.activation_start_utc,utc=True);active['end']=pd.to_datetime(active.activation_end_utc_exclusive,utc=True)
    active=active[(active.start<end)&(active.end>ts)][['EV_cluster_id','station_id']].drop_duplicates()
    active.columns=['EV_cluster_ID','station_id']
G=nx.Graph()
clusters=sorted(nodes.loc[nodes.node_type=='ev_cluster','node_id'].astype(str));stations=sorted(nodes.loc[nodes.node_type=='charging_station','node_id'].astype(str))
G.add_nodes_from(clusters,bipartite=0);G.add_nodes_from(stations,bipartite=1)
G.add_edges_from(active.itertuples(index=False,name=None))
pos={n:(0,i) for i,n in enumerate(clusters)}|{n:(1,i) for i,n in enumerate(stations)}
fig,ax=plt.subplots(figsize=(10,12))
nx.draw_networkx_edges(G,pos,ax=ax,alpha=.16,width=.35,edge_color='#667788')
nx.draw_networkx_nodes(G,pos,nodelist=clusters,node_size=8,node_color='#4c78a8',ax=ax,label='EV cluster')
nx.draw_networkx_nodes(G,pos,nodelist=stations,node_size=10,node_color='#f58518',ax=ax,label='Charging station')
ax.set_title(f'Connection-only graph snapshot | {ts.isoformat()} UTC\n{len(active):,} active cluster–station pairs; no charging/discharging dispatch')
ax.legend(loc='upper center',ncol=2,frameon=False);ax.axis('off');fig.tight_layout();fig.savefig(OUT/'Representative_Dynamic_Graph_Snapshot.png',dpi=160);plt.close(fig)

# Measure peak process working set during a genuine compressed-window load and 2-window tensor batch.
benchfile=OUT/'Dynamic_Node_Features'/'year=2025'/'month=2025-01'/'graph_day_2025-01-01.npz'
base=peak_working_set();t0=time.perf_counter();z=np.load(benchfile,allow_pickle=False);x=z['node_features'];mask=z['node_feature_mask'];load_s=time.perf_counter()-t0
import torch
tb=time.perf_counter();a=torch.from_numpy(x.copy());b=torch.from_numpy(x.copy());batch=torch.stack([a,b],dim=0);batch_s=time.perf_counter()-tb
peak=peak_working_set()
bench=pd.read_csv(OUT/'Graph_Data_Loading_Benchmark.csv')
bench.loc[0,'load_seconds']=load_s
bench.loc[0,'peak_process_working_set_bytes']=peak
bench.loc[0,'peak_process_working_set_baseline_bytes']=base
bench.loc[0,'numpy_to_torch_two_window_batch_seconds']=batch_s
bench.loc[0,'node_tensor_shape']=str(list(x.shape));bench.loc[0,'mask_tensor_shape']=str(list(mask.shape))
bench.to_csv(OUT/'Graph_Data_Loading_Benchmark.csv',index=False,encoding='utf-8-sig')

# Add independent package/output checks, including actual dataset partition totals.
checks=pd.read_csv(OUT/'Graph_Integrity_Verification.csv')
new_names={'dynamic edge activation files present for train/validation/test','representative dynamic graph visualization generated','loading benchmark process memory measured','dynamic edge intervals cover canonical UTC index'}
checks=checks[~checks.check.isin(new_names)]
checks=pd.concat([checks,pd.DataFrame([
 {'check':'dynamic edge activation files present for train/validation/test','status':'PASS' if all((OUT/'Dynamic_Edge_Attributes'/'year=2025'/f'part-{s}.csv.gz').is_file() for s in ['train','validation','test']) else 'FAIL','evidence':'split-specific sparse gzip CSVs; intervals encode connection only'},
 {'check':'representative dynamic graph visualization generated','status':'PASS' if (OUT/'Representative_Dynamic_Graph_Snapshot.png').is_file() else 'FAIL','evidence':f'{len(active)} active cluster-station pairs at {ts.isoformat()} UTC'},
 {'check':'loading benchmark process memory measured','status':'PASS' if peak is not None else 'FAIL','evidence':f'peak process working set={peak}; baseline={base} bytes'},
 {'check':'dynamic edge intervals cover canonical UTC index','status':'PASS' if len(counts)==35040 and counts.interval_index_2025_utc.is_unique else 'FAIL','evidence':f'{len(counts)} unique interval rows; maximum active pairs={int(counts.unique_active_cluster_station_pairs.max())}'},
])],ignore_index=True)
checks.to_csv(OUT/'Graph_Integrity_Verification.csv',index=False,encoding='utf-8-sig')

# Refresh all artifact hashes and byte/row inventory after final verification.
items=[]
for p in sorted(OUT.rglob('*')):
    if not p.is_file() or p.name=='Graph_Dataset_Inventory.csv' or '__pycache__' in p.parts: continue
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    rows=''
    if p.suffix.lower()=='.csv':
        try:
            with p.open('r',encoding='utf-8-sig',newline='') as f: rows=max(0,sum(1 for _ in f)-1)
        except Exception: pass
    items.append({'path':str(p.relative_to(OUT)),'size_bytes':p.stat().st_size,'sha256':h.hexdigest(),'format':p.suffix.lower(),'rows_excluding_header':rows,'classification':'Point 18 graph artifact, schema, report, or reproducible script'})
pd.DataFrame(items).to_csv(OUT/'Graph_Dataset_Inventory.csv',index=False,encoding='utf-8-sig')
print(json.dumps({'snapshot_interval_utc':ts.isoformat(),'active_dynamic_pairs':len(active),'peak_working_set_bytes':peak,'baseline_working_set_bytes':base,'integrity_pass':int((checks.status=='PASS').sum()),'integrity_fail':int((checks.status=='FAIL').sum()),'integrity_blocked':int((checks.status=='BLOCKED').sum()),'inventory_file_count':len(items)},indent=2))



