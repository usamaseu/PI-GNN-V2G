import torch
from torch import nn
from .temporal_encoder import ManuscriptTemporalEncoding
from .graph_attention import SparseGraphStack
from .prediction_heads import PredictionHeads

class PIGNNV2G(nn.Module):
    """Development candidate. Complete manuscript architecture remains blocked by underspecified equations."""
    def __init__(self,input_dim=21,hidden=128,heads=4,layers=3,dropout=.1):
        super().__init__(); self.input=nn.Linear(input_dim+4,hidden); self.temporal=ManuscriptTemporalEncoding(); self.gnn=SparseGraphStack(hidden,heads,layers,dropout); self.heads=PredictionHeads(hidden)
    def forward(self,x,edge_index,utc_minutes):
        # x [N,F], utc_minutes broadcasts one timestamp per graph snapshot.
        te=self.temporal(utc_minutes).to(x.device); te=te.expand(x.shape[0],-1) if te.ndim==1 else te
        h=self.input(torch.cat([x,te],dim=-1)); h,alpha=self.gnn(h,edge_index); return self.heads(h),alpha
