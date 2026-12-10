import torch
from pignn_v2g.graph_attention import SparseGraphStack
from pignn_v2g.graph_attention import EdgeAwareAttention

def test_sparse_gat_forward_backward():
    torch.manual_seed(42)
    x=torch.randn(8,128,requires_grad=True)
    edge=torch.tensor([[0,1,2,3,4,5,6,7],[1,2,3,4,5,6,7,0]])
    model=SparseGraphStack(128,4,3,.1)
    y,a=model(x,edge)
    assert y.shape==(8,128) and all(torch.isfinite(z).all() for z in a)
    y.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

def test_attention_coefficients_normalize_by_destination():
    layer=EdgeAwareAttention(8,8,2,dropout=0.0).eval()
    x=torch.randn(4,8)
    edge=torch.tensor([[0,1,2,3,1],[1,1,1,2,2]])
    _,alpha=layer(x,edge)
    for dst in torch.unique(edge[1]):
        assert torch.allclose(alpha[edge[1]==dst].sum(0),torch.ones(2),atol=1e-6)
