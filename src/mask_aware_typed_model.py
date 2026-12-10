"""Mask-aware typed graph reconstruction candidate; original typed candidate remains unchanged."""
import torch
from torch import nn
from torch.nn import functional as F
from pathlib import Path
import sys
from pignn_v2g.typed_model import RelationAttention,TypedMessageLayer
from pignn_v2g.temporal_encoder import ManuscriptTemporalEncoding

class MaskAwareTypedGraphCandidate(nn.Module):
    """Eq.36 missingness-aware candidate: [h, observed psi, psi mask]."""
    def __init__(self,node_types,edge_types,dynamic_dim=21,static_dim=58,hidden=128,heads=4,layers=3,dropout=.1,edge_dim=10,psi_dim=4):
        super().__init__(); self.node_types=list(node_types); self.edge_types=list(edge_types); self.hidden=hidden; self.psi_dim=psi_dim
        self.temporal=ManuscriptTemporalEncoding()
        self.wx=nn.ModuleDict({t:nn.Linear(dynamic_dim,hidden,bias=False) for t in node_types})
        self.wp=nn.ModuleDict({t:nn.Linear(static_dim,hidden,bias=False) for t in node_types}); self.wt=nn.Linear(4,hidden,bias=False)
        self.layers=nn.ModuleList([TypedMessageLayer(node_types,edge_types,hidden,heads,edge_dim,dropout) for _ in range(layers)])
        self.missing_psi=nn.ParameterDict({t:nn.Parameter(torch.zeros(psi_dim)) for t in node_types})
        augmented=hidden+3*psi_dim
        self.ev_head=nn.Linear(augmented,2); self.transformer_head=nn.Linear(augmented,2)
        self.incentive_head=nn.Linear(2*augmented+2,1)
    def forward(self,x_dict,p_dict,edge_index_dict,edge_attr_dict,time_hours,psi_values,psi_available,psi_applicable,ev_transformer_index,grid_intensity,electricity_price):
        tau=self.temporal(time_hours); h={t:self.wx[t](x_dict[t])+self.wp[t](p_dict[t])+self.wt(tau).expand(x_dict[t].shape[0],-1) for t in self.node_types}
        att=[]
        for layer in self.layers:
            h,a=layer(h,edge_index_dict,edge_attr_dict); att.append(a)
        augmented={}
        for t in self.node_types:
            available=psi_available[t].bool(); applicable=psi_applicable[t].bool()
            if torch.any(available & ~applicable): raise ValueError('An available physics input must also be applicable.')
            val=torch.where(available,psi_values[t],self.missing_psi[t].expand_as(psi_values[t]))
            # Separate applicability and availability bits distinguish true zero, missing input and inapplicable node type.
            augmented[t]=torch.cat([h[t],val,available.to(h[t].dtype),applicable.to(h[t].dtype)],dim=-1)
        zi=augmented['ev_cluster']; zt=augmented['transformer'][torch.as_tensor(ev_transformer_index,device=zi.device,dtype=torch.long)]
        rho=torch.as_tensor(grid_intensity,device=zi.device,dtype=zi.dtype).expand(zi.shape[0],1); price=torch.as_tensor(electricity_price,device=zi.device,dtype=zi.dtype).expand(zi.shape[0],1)
        return {'hidden':h,'augmented':augmented,'attention':att,'ev_raw':self.ev_head(zi),'transformer_raw':self.transformer_head(augmented['transformer']),'incentive_raw':self.incentive_head(torch.cat([zi,zt,rho,price],dim=-1)).squeeze(-1)}
