import torch
from torch import nn
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax

class EdgeAwareAttention(MessagePassing):
    """Sparse relation-level multi-head attention; formula details beyond manuscript text remain candidate."""
    def __init__(self, in_channels, hidden=128, heads=4, edge_dim=None, dropout=.1):
        super().__init__(aggr='add',node_dim=0); self.heads=heads; self.d=hidden//heads
        if hidden%heads: raise ValueError('hidden must be divisible by heads')
        self.q=nn.Linear(in_channels,hidden,bias=False); self.k=nn.Linear(in_channels,hidden,bias=False); self.v=nn.Linear(in_channels,hidden,bias=False)
        self.edge=nn.Linear(edge_dim,heads,bias=False) if edge_dim else None
        self.out=nn.Linear(hidden,hidden); self.drop=nn.Dropout(dropout); self.scale=self.d**-.5
    def forward(self,x,edge_index,edge_attr=None):
        n=x.shape[0]; q=self.q(x).view(n,self.heads,self.d); k=self.k(x).view(n,self.heads,self.d); v=self.v(x).view(n,self.heads,self.d)
        src,dst=edge_index
        score=(q[dst]*k[src]).sum(-1)*self.scale
        if self.edge is not None:
            if edge_attr is None: raise ValueError('edge_attr required for this relation')
            score=score+self.edge(edge_attr)
        alpha=softmax(score,dst,num_nodes=n); alpha=self.drop(alpha)
        msg=v[src]*alpha.unsqueeze(-1); out=x.new_zeros((n,self.heads,self.d)); out.index_add_(0,dst,msg)
        return self.out(out.reshape(n,-1)),alpha

class BipartiteEdgeAttention(nn.Module):
    def __init__(self,hidden=128,heads=4,dropout=.1,edge_dim=None):
        super().__init__(); self.heads=heads; self.d=hidden//heads
        self.q=nn.Linear(hidden,hidden,bias=False); self.k=nn.Linear(hidden,hidden,bias=False); self.v=nn.Linear(hidden,hidden,bias=False); self.out=nn.Linear(hidden,hidden); self.drop=nn.Dropout(dropout); self.scale=self.d**-.5; self.edge=nn.Linear(edge_dim,heads,bias=False) if edge_dim else None
    def forward(self,x_src,x_dst,edge_index,edge_attr=None):
        src,dst=edge_index; q=self.q(x_dst).view(-1,self.heads,self.d); k=self.k(x_src).view(-1,self.heads,self.d); v=self.v(x_src).view(-1,self.heads,self.d)
        score=(q[dst]*k[src]).sum(-1)*self.scale
        if self.edge is not None:
            if edge_attr is None: raise ValueError('edge_attr required for this relation')
            score=score+self.edge(edge_attr)
        alpha=softmax(score,dst,num_nodes=x_dst.shape[0]); alpha=self.drop(alpha); msg=v[src]*alpha.unsqueeze(-1)
        out=x_dst.new_zeros((x_dst.shape[0],self.heads,self.d)); out.index_add_(0,dst,msg)
        return self.out(out.reshape(x_dst.shape[0],-1)),alpha

class SparseGraphStack(nn.Module):
    def __init__(self,hidden=128,heads=4,layers=3,dropout=.1):
        super().__init__(); self.layers=nn.ModuleList([EdgeAwareAttention(hidden,hidden,heads,dropout=dropout) for _ in range(layers)]); self.norm=nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
    def forward(self,x,edge_index):
        weights=[]
        for layer,norm in zip(self.layers,self.norm):
            y,a=layer(x,edge_index); x=norm(x+y); weights.append(a)
        return x,weights
