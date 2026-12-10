import torch
from torch import nn
from torch import nn
from .graph_attention import EdgeAwareAttention, BipartiteEdgeAttention

class TypedMessagePassing(nn.Module):
    """Relation-specific sparse message passing; heterogeneous types retained."""
    def __init__(self,metadata,hidden=128,heads=4,dropout=.1,edge_dim=5):
        super().__init__(); self.relations=list(metadata[1]); self.layers=nn.ModuleList([EdgeAwareAttention(hidden,hidden,heads,edge_dim=edge_dim,dropout=dropout) if r[0]==r[2] else BipartiteEdgeAttention(hidden,heads,dropout,edge_dim=edge_dim) for r in self.relations]); self.norms=nn.ModuleDict({nt:nn.LayerNorm(hidden) for nt in metadata[0]})
    def forward(self,x_dict,edge_index_dict,edge_attr_dict=None):
        # HeteroConv's generic call does not forward edge attributes to custom layers;
        # perform explicit relation dispatch to preserve edge features.
        out={k:torch.zeros_like(v) for k,v in x_dict.items()}
        for rel,layer in zip(self.relations,self.layers):
            if rel not in edge_index_dict: continue
            src,_,dst=rel; ei=edge_index_dict[rel]
            if src==dst: y,_=layer(x_dict[src],ei,(edge_attr_dict or {}).get(rel))
            else: y,_=layer(x_dict[src],x_dict[dst],ei,(edge_attr_dict or {}).get(rel))
            out[dst]=out[dst]+y
        return {k:self.norms[k](x_dict[k]+out[k]) for k in x_dict}
