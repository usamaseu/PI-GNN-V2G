import torch
from pignn_v2g.typed_model import ManuscriptAlignedTypedGNN

def test_typed_attention_empty_relations_and_isolated_nodes():
    nodes=['ev_cluster','charging_station','transformer']
    rel=[('ev_cluster','available_at','charging_station')]
    m=ManuscriptAlignedTypedGNN(nodes,rel,21,4,hidden=16,heads=4,layers=2,dropout=0.,edge_dim=10)
    x={n:torch.randn(3,21) for n in nodes}; p={n:torch.randn(3,4) for n in nodes}
    ei={rel[0]:torch.tensor([[0,1],[0,0]])}; e={rel[0]:torch.randn(2,10)}
    psi={n:torch.zeros(v.shape[0],4) for n,v in x.items()}
    o=m(x,p,ei,e,torch.tensor(1.),psi,torch.tensor([0,0,0]),torch.tensor(200.),torch.tensor(40.))
    loss=o['ev_raw'].square().mean()+o['incentive_raw'].square().mean(); loss.backward()
    assert o['ev_raw'].shape==(3,2) and torch.isfinite(o['ev_raw']).all()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())

def test_typed_model_empty_edges_stays_finite():
    nodes=['ev_cluster','transformer']; rel=[]; m=ManuscriptAlignedTypedGNN(nodes,rel,21,4,16,4,3,0.,10)
    x={'ev_cluster':torch.randn(2,21),'transformer':torch.randn(1,21)}
    o=m(x,{'ev_cluster':torch.randn(2,4),'transformer':torch.randn(1,4)},{},{},torch.tensor(2.),{k:torch.zeros(v.shape[0],4) for k,v in x.items()},torch.tensor([0,0]),torch.tensor(100.),torch.tensor(30.))
    assert torch.isfinite(o['ev_raw']).all()
