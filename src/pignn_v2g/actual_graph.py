"""Build typed tensor inputs for one prepared training day without loading annual tensors."""
import numpy as np, torch
from .dataset_loader import load_static_node_attributes,load_dynamic_session_edges

def typed_inputs(window,graph_root,interval_index,dynamic=None):
    attrs=load_static_node_attributes(graph_root); x={}; p={}; ei={}; ea={}
    for typ,data in window.node_items():
        x[typ]=data.temporal_x[interval_index]
        a=attrs[typ]; p[typ]=torch.from_numpy(np.concatenate([a['values'],a['mask'].astype(np.float32)],axis=1))
    for rel in window.edge_types:
        ei[rel]=window[rel].edge_index
        vals=window[rel].edge_attr; mask=window[rel].edge_attr_mask
        ea[rel]=torch.cat([vals,mask.to(vals.dtype)],dim=1)
    if dynamic is not None:
        active=np.flatnonzero(dynamic['active'][interval_index])
        if len(active):
            edge=dynamic['edge_index'][:,active]
            rel=('ev_cluster','dynamic_connection_availability','charging_station')
            # Eq.3 has five edge attributes; κ is active. Availability is not dispatch.
            feat=np.zeros((len(active),10),dtype=np.float32); feat[:,4]=1.; feat[:,9]=1.
            ei[rel]=torch.from_numpy(edge); ea[rel]=torch.from_numpy(feat)
            rev=('charging_station','dynamic_connection_availability_reverse','ev_cluster')
            ei[rev]=torch.from_numpy(edge[::-1].copy()); ea[rev]=torch.from_numpy(feat.copy())
    return x,p,ei,ea
