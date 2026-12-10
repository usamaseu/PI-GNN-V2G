import numpy as np
from pignn_v2g.coupled_projection import project_shared_transformers

def _run(cap, target=.6):
    return project_shared_transformers(np.array([[6.,6.],[6.,6.]]),np.zeros((2,2)),np.ones((2,2)),np.ones(2),np.array([10.,10.]),np.array([.5,.5]),.25,7.2,6.6,.908,.9,.2,.8,np.array([target,target]),np.array([10.,10.]),np.array([0,0]),np.array([cap]),base_load_kw=np.array([[1.,1.]]))

def test_a_known_feasible_shared_transformer_case():
    r=_run(10.)
    assert r['violations']['solver_success'] and r['violations']['departure']<1e-5 and r['violations']['transformer_kw']<1e-5

def test_b_known_infeasible_departure_capacity_case():
    r=_run(1.,target=.8)
    assert not r['violations']['solver_success'] or r['violations']['departure']>1e-3

def test_c_multiple_evs_share_transformer_limits():
    r=_run(10.)
    assert np.max(r['transformer_active_load_kw'])<=10.+1e-5

def test_projection_reports_solver_details():
    r=_run(10.)
    assert r['solver'].startswith('scipy.optimize.SLSQP') and 'solver_message' in r['violations']
