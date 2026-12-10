import numpy as np
import pytest
from sparse_bidirectional_projection import ProjectionInput,solve_sparse_projection

def fixture(n=2,T=3):
    return ProjectionInput(initial_soc=np.full(n,.5),capacity_kwh=np.full(n,10.),eta_charge=np.full(n,.9),eta_discharge=np.full(n,.9),p_charge_max_kw=np.full(n,4.),p_discharge_max_kw=np.full(n,3.),connected=np.ones((n,T),bool),v2g_eligible=np.array([True]+[False]*(n-1)),overlap_h=np.full((n,T),.25),soc_min=np.full(n,.2),soc_max=np.full(n,.8),soc_target=np.full(n,.55),daily_discharge_kwh=np.full(n,1.),transformer_index=np.zeros(n,int),transformer_net_import_limit_kw=np.full((1,T),5.),request_charge_weight=np.ones((n,T)),request_discharge_weight=np.ones((n,T))*1.2,station_index=np.zeros(n,int),station_port_count=np.array([n]))

def test_sparse_milp_constraints_and_independent_checks():
    x=fixture(); r=solve_sparse_projection(x)
    assert r['success']; assert r['variable_count']>0 and r['nnz']>0
    assert np.all(r['charge_mode']+r['discharge_mode']<=1)
    assert np.all(r['p_charge_kw']<=x.p_charge_max_kw[:,None]+1e-7)
    assert np.all(r['p_discharge_kw'][1]==0)
    assert np.all(r['p_charge_kw'].sum(axis=0)-r['p_discharge_kw'].sum(axis=0)<=5+1e-7)
    assert np.all(r['soc_after']>=x.soc_min[:,None]-1e-7) and np.all(r['soc_after']<=x.soc_max[:,None]+1e-7)

def test_port_conflict_rejected():
    x=fixture(n=2,T=1); x.station_port_count=np.array([1])
    with pytest.raises(ValueError,match='port occupancy'):
        solve_sparse_projection(x)
