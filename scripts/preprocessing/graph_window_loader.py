from pathlib import Path
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parent

def load_graph_window(date_utc: str):
    """Load one 96-step dynamic node tensor plus shared static typed topology."""
    date=pd.Timestamp(date_utc).strftime('%Y-%m-%d')
    p=ROOT/'Dynamic_Node_Features'/'year=2025'/f'month={date[:7]}'/f'graph_day_{date}.npz'
    if not p.is_file(): raise FileNotFoundError(p)
    with np.load(p,allow_pickle=False) as z:
        window={k:z[k].copy() for k in ('node_features','node_feature_mask')}
    with np.load(ROOT/'graph_topology.npz',allow_pickle=False) as z:
        topology={}
        for k in z.files:
            try: topology[k]=z[k].copy()
            except ValueError: continue # metadata object arrays are intentionally not unpickled
    return {'date_utc':date,'node_features':window['node_features'],'node_feature_mask':window['node_feature_mask'],'topology':topology}

def iter_connection_edges(split: str, chunksize: int=100_000):
    """Stream exact sparse session-edge intervals; active means connected, not dispatch."""
    if split not in {'train','validation','test','outside'}: raise ValueError(split)
    p=ROOT/'Dynamic_Edge_Attributes'/'year=2025'/f'part-{split}.csv.gz'
    if not p.is_file(): raise FileNotFoundError(p)
    yield from pd.read_csv(p,chunksize=chunksize)

if __name__=='__main__':
    x=load_graph_window('2025-01-01')
    assert x['node_features'].shape==(96,453,21)
    assert x['node_feature_mask'].shape==x['node_features'].shape
    assert len(x['topology'])>0
    print({'date_utc':x['date_utc'],'node_features':list(x['node_features'].shape),'mask':list(x['node_feature_mask'].shape),'typed_topology_arrays':len(x['topology']),'first_dynamic_chunk_rows':len(next(iter_connection_edges('train',chunksize=1000)))})
