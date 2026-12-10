from pathlib import Path
import sys
import numpy as np
import pandas as pd
from torch_geometric.data import HeteroData

def load_window(graph_root, date_utc, training_only=True):
    root=Path(graph_root)
    if training_only:
        manifest=pd.read_csv(root/'Graph_Window_Manifest.csv')
        date=str(pd.Timestamp(date_utc).date())
        hits=manifest[manifest.astype(str).apply(lambda c:c.str.contains(date,regex=False)).any(axis=1)]
        if not hits.empty and not any('train' in str(v).lower() for v in hits.iloc[0].values):
            raise PermissionError(f'{date} is not verified as training data')
    sys.path.insert(0,str(root))
    from graph_window_loader import load_graph_window
    x=load_graph_window(str(date_utc)); return to_heterodata(x)

def to_heterodata(window):
    top=window['topology']; data=HeteroData()
    # Split the canonical inventory into true node types while preserving global IDs.
    x=np.asarray(window['node_features'],dtype=np.float32)
    mask=np.asarray(window['node_feature_mask'],dtype=bool)
    if x.ndim!=3 or x.shape[0]!=96 or x.shape[-1]!=21: raise ValueError(f'Unexpected feature shape {x.shape}')
    import torch
    root=Path(__file__).resolve().parents[2]/'20_Dynamic_Heterogeneous_Graph'
    nodes=pd.read_csv(root/'Heterogeneous_Graph_Node_Inventory.csv').sort_values('node_index')
    if len(nodes)!=x.shape[1]: raise ValueError('Node inventory does not match dynamic feature axis')
    global_to_local={}; node_types={}
    for typ,frame in nodes.groupby('node_type',sort=True):
        ids=frame['node_index'].astype(int).to_numpy(); global_to_local.update({int(g):(str(typ),i) for i,g in enumerate(ids)})
        node_types[str(typ)]=ids
        data[str(typ)].x=torch.from_numpy(x[:,ids,:].mean(axis=0).copy())
        data[str(typ)].x_mask=torch.from_numpy(mask[:,ids,:].any(axis=0).copy())
        data[str(typ)].temporal_x=torch.from_numpy(x[:,ids,:].copy())
    edges=pd.read_csv(root/'Static_Edge_Attributes.csv')
    idmap=nodes.set_index('node_id')['node_type'].to_dict()
    idxmap=nodes.set_index('node_id')['node_index'].astype(int).to_dict()
    for relation,frame in edges.groupby('relation_type',sort=False):
        src_ids=frame['source_node_id'].astype(str).tolist(); dst_ids=frame['target_node_id'].astype(str).tolist()
        if not src_ids: continue
        src_type=idmap[src_ids[0]]; dst_type=idmap[dst_ids[0]]
        if any(idmap[s]!=src_type for s in src_ids) or any(idmap[d]!=dst_type for d in dst_ids):
            raise ValueError(f'Relation {relation} has inconsistent node types')
        src_idx=np.array([global_to_local[idxmap[s]][1] for s in src_ids],dtype=np.int64)
        dst_idx=np.array([global_to_local[idxmap[d]][1] for d in dst_ids],dtype=np.int64)
        rel=(src_type,str(relation),dst_type)
        data[rel].edge_index=torch.from_numpy(np.stack([src_idx,dst_idx]))
        cols=[c for c in ('resistance_ohm','reactance_ohm','capacity_MVA','electrical_distance_km','connection_indicator_static') if c in frame]
        if cols:
            arr=frame[cols].to_numpy(dtype=np.float32)
            applicability=np.isfinite(arr)
            data[rel].edge_attr=torch.from_numpy(np.nan_to_num(arr,nan=0.0))
            data[rel].edge_attr_mask=torch.from_numpy(applicability)
    data.date_utc=str(window['date_utc'])
    return data

def load_dynamic_session_edges(graph_root, date_utc, split='train', chunksize=100_000):
    """Return exact 15-minute session/cluster-station overlaps for one eligible day.

    The dynamic relation means connected/available, never a charging action. Reads only
    the requested split in chunks and retains overnight overlap within the requested day.
    """
    if split!='train': raise PermissionError('Point 22 implementation smoke tests are restricted to train')
    root=Path(graph_root); date=pd.Timestamp(date_utc,tz='UTC'); start=date; end=start+pd.Timedelta(days=1)
    manifest=pd.read_csv(root/'Graph_Window_Manifest.csv')
    row=manifest[manifest['date_utc'].astype(str)==date.strftime('%Y-%m-%d')]
    if row.empty or row.iloc[0]['split']!='train' or not bool(row.iloc[0]['candidate_usable_window']):
        raise PermissionError('Requested date is not an eligible training window')
    p=root/'Dynamic_Edge_Attributes'/'year=2025'/f'part-{split}.csv.gz'; pieces=[]
    for chunk in pd.read_csv(p,chunksize=chunksize):
        a=pd.to_datetime(chunk['activation_start_utc'],utc=True); b=pd.to_datetime(chunk['activation_end_utc_exclusive'],utc=True)
        take=(a<end)&(b>start)&chunk['eligible_for_window_graph'].astype(bool)&~chunk['template_quarantined'].astype(bool)&~chunk['cross_partition_session'].astype(bool)
        if take.any(): pieces.append(chunk.loc[take].copy())
    if not pieces: return {'edge_index':np.empty((2,0),dtype=np.int64),'active':np.zeros((96,0),bool),'overlap_hours':np.zeros((96,0),np.float32),'records':0}
    df=pd.concat(pieces,ignore_index=True).drop_duplicates(['session_id','EV_cluster_id','station_id'])
    pairs=df[['EV_cluster_id','station_id']].drop_duplicates().reset_index(drop=True); pair_idx={(r.EV_cluster_id,r.station_id):i for i,r in pairs.iterrows()}
    node=pd.read_csv(root/'Heterogeneous_Graph_Node_Inventory.csv'); local={}
    for typ,g in node.groupby('node_type',sort=True):
        local.update({r.node_id:(str(typ),i) for i,r in enumerate(g.sort_values('node_index').itertuples())})
    active=np.zeros((96,len(pairs)),bool); overlap=np.zeros((96,len(pairs)),np.float32)
    for r in df.itertuples():
        a=max(pd.Timestamp(r.activation_start_utc),start); b=min(pd.Timestamp(r.activation_end_utc_exclusive),end)
        for t in range(96):
            l=start+pd.Timedelta(minutes=15*t); u=l+pd.Timedelta(minutes=15); seconds=max(0,(min(b,u)-max(a,l)).total_seconds())
            if seconds:
                j=pair_idx[(r.EV_cluster_id,r.station_id)]; active[t,j]=True; overlap[t,j]+=seconds/3600
    ev_idx=np.array([local[r.EV_cluster_id][1] for r in pairs.itertuples()]); st_idx=np.array([local[r.station_id][1] for r in pairs.itertuples()])
    return {'edge_index':np.stack([ev_idx,st_idx]),'active':active,'overlap_hours':overlap,'records':len(df)}

def load_static_node_attributes(graph_root):
    """Load available numeric static attributes with explicit missingness channels."""
    root=Path(graph_root); inv=pd.read_csv(root/'Heterogeneous_Graph_Node_Inventory.csv').sort_values('node_index')
    raw=pd.read_csv(root/'Static_Node_Features.csv')
    numeric=[c for c in raw.select_dtypes(include=[np.number]).columns if c not in {'node_index'}]
    merged=inv[['node_id','node_type','node_index']].merge(raw[['node_id']+numeric],on='node_id',how='left',validate='one_to_one').sort_values('node_index')
    result={}
    for typ,g in merged.groupby('node_type',sort=True):
        vals=g[numeric].to_numpy(dtype=np.float32); mask=np.isfinite(vals)
        # Missing static quantities are stored as zero only with a parallel explicit mask.
        result[str(typ)]={'values':np.nan_to_num(vals,nan=0.,posinf=0.,neginf=0.),'mask':mask,'feature_names':numeric}
    return result
