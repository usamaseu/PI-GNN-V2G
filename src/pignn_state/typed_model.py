"""Typed Eq.30-45 implementation using six node types and relation-specific Eq.33-35."""
import torch
from torch import nn
from torch.nn import functional as F
from .temporal_encoder import ManuscriptTemporalEncoding

def _key(rel): return 'rel_'+'_'.join(rel)

class RelationAttention(nn.Module):
    def __init__(self,hidden=128,heads=4,edge_dim=10,dropout=.1,negative_slope=.2):
        super().__init__(); self.hidden=hidden; self.heads=heads; self.d=hidden//heads; self.drop=nn.Dropout(dropout); self.negative_slope=negative_slope
        if hidden%heads: raise ValueError('hidden must be divisible by heads')
        self.wh=nn.Linear(hidden,hidden,bias=False); self.we=nn.Linear(edge_dim,hidden,bias=False)
        self.attn=nn.Parameter(torch.empty(heads,3*self.d)); self.wm=nn.Linear(hidden+edge_dim,hidden,bias=False); nn.init.xavier_uniform_(self.attn)
    def forward(self,h_src,h_dst,edge_index,e):
        src,dst=edge_index
        if src.numel()==0: return h_dst.new_zeros((h_dst.shape[0],self.hidden)),h_dst.new_zeros((0,self.heads))
        hs=self.wh(h_src).view(-1,self.heads,self.d); hd=self.wh(h_dst).view(-1,self.heads,self.d); he=self.we(e).view(-1,self.heads,self.d)
        joint=torch.cat([hs[src],hd[dst],he],dim=-1); score=F.leaky_relu((joint*self.attn).sum(-1),negative_slope=self.negative_slope)
        # Stable softmax normalized over incoming neighbors of each destination node.
        from torch_geometric.utils import softmax
        alpha=softmax(score,dst,num_nodes=h_dst.shape[0]); msg=self.wm(torch.cat([h_src[src],e],dim=-1)).view(-1,self.heads,self.d)
        out=h_dst.new_zeros((h_dst.shape[0],self.heads,self.d)); out.index_add_(0,dst,self.drop(alpha).unsqueeze(-1)*msg)
        return out.reshape(h_dst.shape[0],self.hidden),alpha

class TypedMessageLayer(nn.Module):
    def __init__(self,node_types,edge_types,hidden=128,heads=4,edge_dim=10,dropout=.1):
        super().__init__(); self.node_types=list(node_types); self.edge_types=list(edge_types)
        self.relations=nn.ModuleDict({_key(r):RelationAttention(hidden,heads,edge_dim,dropout) for r in edge_types})
        self.self_proj=nn.ModuleDict({t:nn.Linear(hidden,hidden,bias=True) for t in node_types}); self.norm=nn.ModuleDict({t:nn.LayerNorm(hidden) for t in node_types})
    def forward(self,h,edge_index,edge_attr):
        agg={t:torch.zeros_like(h[t]) for t in self.node_types}; att={}
        for rel in self.edge_types:
            if rel not in edge_index: continue
            src,name,dst=rel; msg,a=self.relations[_key(rel)](h[src],h[dst],edge_index[rel],edge_attr[rel]); agg[dst]=agg[dst]+msg; att[rel]=a
        return {t:self.norm[t](F.elu(self.self_proj[t](h[t])+agg[t])) for t in self.node_types},att

class ManuscriptAlignedTypedGNN(nn.Module):
    def __init__(self,node_types,edge_types,dynamic_dim=21,static_dim=1,hidden=128,heads=4,layers=3,dropout=.1,edge_dim=10):
        super().__init__(); self.node_types=list(node_types); self.edge_types=list(edge_types); self.temporal=ManuscriptTemporalEncoding()
        self.wx=nn.ModuleDict({t:nn.Linear(dynamic_dim,hidden,bias=False) for t in node_types}); self.wp=nn.ModuleDict({t:nn.Linear(static_dim,hidden,bias=False) for t in node_types}); self.wt=nn.Linear(4,hidden,bias=False)
        self.layers=nn.ModuleList([TypedMessageLayer(node_types,edge_types,hidden,heads,edge_dim,dropout) for _ in range(layers)])
        # Eq.41-43 prediction heads. Physics-augmented z has h plus four indicators.
        self.ev_head=nn.Linear(hidden+4,2); self.transformer_head=nn.Linear(hidden+4,2); self.incentive_head=nn.Linear(2*(hidden+4)+2,1)
    def forward(self,x_dict,p_dict,edge_index_dict,edge_attr_dict,time_hours,physics_psi,ev_transformer_index,grid_intensity,electricity_price):
        if physics_psi is None: raise ValueError('Eq.36 physics-augmented indicators must be explicitly supplied with applicability status')
        tau=self.temporal(time_hours); h={t:self.wx[t](x_dict[t])+self.wp[t](p_dict[t])+self.wt(tau).expand(x_dict[t].shape[0],-1) for t in self.node_types}
        att=[]
        for layer in self.layers:
            h,a=layer(h,edge_index_dict,edge_attr_dict); att.append(a)
        z={t:torch.cat([h[t],physics_psi[t]],dim=-1) for t in self.node_types}
        if 'ev_cluster' not in z or 'transformer' not in z: raise KeyError('Eq.41/43 require EV-cluster and transformer node types')
        z_ev=z['ev_cluster']; z_tf=z['transformer'][torch.as_tensor(ev_transformer_index,device=z_ev.device,dtype=torch.long)]
        rho=torch.as_tensor(grid_intensity,device=z_ev.device,dtype=z_ev.dtype).expand(z_ev.shape[0],1); pi=torch.as_tensor(electricity_price,device=z_ev.device,dtype=z_ev.dtype).expand(z_ev.shape[0],1)
        out={'hidden':h,'augmented':z,'attention':att,'ev_raw':self.ev_head(z_ev),'incentive_raw':self.incentive_head(torch.cat([z_ev,z_tf,rho,pi],dim=-1)).squeeze(-1)}
        if 'transformer' in z: out['transformer_raw']=self.transformer_head(z['transformer'])
        return out
