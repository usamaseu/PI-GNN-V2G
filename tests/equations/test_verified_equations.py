import torch
import pytest
from pignn_v2g.verified_equations import *
from pignn_v2g.prediction_heads import bound_predicted_powers,select_action
from pignn_v2g.physics_informed_loss import equation47_total

def test_eq8_soc_expected():
    got=soc_update(torch.tensor(.5),torch.tensor(7.2),torch.tensor(0.),.25,60.,.908,.9)
    assert torch.allclose(got,torch.tensor(.52724),atol=1e-6)

def test_eq21_pdf_time_factor_only_on_power_terms():
    got=eq21_revenue(torch.tensor(.2),torch.tensor(6.),torch.tensor(.3),torch.tensor(4.),torch.tensor(.05),torch.tensor(.02),.25)
    assert abs(got.item()-((.2*6-.3*4)*.25+.05-.02))<1e-6

def test_eq24_discharge_and_reference_temperature():
    got=eq24_cycle_literal(.001,torch.tensor(.5),.5,.03,torch.tensor(30.),30.,torch.tensor(6.),60.,.25)
    assert torch.allclose(got,torch.tensor(.001*.5**.5*6*.25/60),atol=1e-8)

def test_eq25_calendar_reference_and_temperature():
    a=eq25_calendar(1e-6,.035,torch.tensor(30.),30.,1.)
    b=eq25_calendar(1e-6,.035,torch.tensor(40.),30.,1.)
    assert torch.allclose(a,torch.tensor(1e-6)) and b>a

def test_eq26_actual_terms():
    got=eq26_incentive(torch.tensor(2.),torch.tensor(10.),torch.tensor(100.),torch.tensor(50.),torch.tensor(20.),torch.tensor(100.),torch.tensor(250.),500.,[.1,.2,.3,.4])
    exp=.1*2/10+.2*50/100+.3*20/100+.4*250/500
    assert abs(got.item()-exp)<1e-6

def test_eq27_signed_jain():
    r=torch.tensor([1.,1.]); assert torch.allclose(eq27_jain(r),torch.tensor(1.))

def test_eq50_52_53_55_56_incentive_chain():
    sf=eq50_grid_stress(torch.tensor(1.),torch.tensor(10.),torch.tensor(5.),torch.tensor(10.),torch.tensor(2.),torch.tensor(10.),[.2,.3,.5])
    rc=eq51_renewable_curtailment(torch.tensor(8.),torch.tensor(6.)); cs=eq52_carbon_stress(torch.tensor(200.),400.)
    gamma=eq56_flexibility(torch.tensor(1.),torch.tensor(.6),.2,.8,8.,2.,24.)
    inc=eq53_unconstrained_incentive(.05,[.3,.2,.2,.3],sf,rc,cs,gamma)
    allocated=eq55_budget_scale(torch.stack([inc,inc]),torch.tensor(.2))
    assert torch.isfinite(allocated).all() and abs(allocated.sum().item()-.2)<1e-6

def test_eq28_gradient():
    vals=[torch.tensor(float(i+1),requires_grad=True) for i in range(9)]
    y=eq28_objective([.1]*9,*vals); y.backward(); assert all(v.grad is not None for v in vals)

def test_eq37_40_residual_examples():
    assert eq37_soc_violation(torch.tensor([.1,.9]),.2,.8).item()==pytest.approx(.2)
    assert eq38_transformer_violation(torch.tensor([12.]),torch.tensor([10.])).item()==pytest.approx(.2)
    assert eq39_power_balance_violation(torch.tensor(5.),torch.tensor(4.),torch.tensor(0.)).item()==pytest.approx(1.)
    assert eq40_ev_power_violation(torch.tensor([8.]),torch.tensor([1.]),torch.tensor([7.]),torch.tensor([6.])).item()==pytest.approx(1.)

def test_eq7_12_20_numeric_chain():
    pch=torch.tensor([2.,1.]); pdis=torch.tensor([0.,1.]); assert torch.allclose(net_ev_power(pch,pdis),torch.tensor([2.,0.]))
    l=feeder_load(torch.tensor([5.]),torch.tensor([[1.,1.]]),pch,pdis,torch.tensor([1.])); assert l.item()==6.
    ov=transformer_overload(l,torch.tensor([5.])); assert ov.item()==1.
    assert violation_ratio(torch.tensor([6.,4.]),torch.tensor([5.,5.])).item()==.5
    bal=balance_residual(torch.tensor(4.),torch.tensor(1.),torch.tensor(0.),pdis,torch.tensor(3.),pch,torch.tensor(0.)); assert bal.item()==0.
    loss=resistive_loss(torch.tensor([2.]),torch.tensor([.5])); assert loss.item()==2.
    ec=carbon_emission(torch.tensor([1.]),torch.tensor(2.),torch.tensor(300.),torch.tensor([400.]),.25); assert ec.item()==250.
    assert total_carbon_emission(torch.tensor([1.,2.])).item()==3.
    assert carbon_cost(50.,torch.tensor(3.)).item()==150.

def test_eq22_23_and_44_45_and_49():
    assert eq22_degradation_cost(100.,60.,.001)==pytest.approx(6.)
    assert eq23_total_soh_loss(torch.tensor(.01),torch.tensor(.02)).item()==pytest.approx(.03)
    pc,pd=bound_predicted_powers(torch.tensor([0.]),torch.tensor([0.]),torch.tensor([1.]),7.2,6.6)
    assert pc.item()==pytest.approx(3.6) and pd.item()==pytest.approx(3.3)
    assert select_action(pc,torch.zeros_like(pd)).item()==1

def test_eq47_gradient_path():
    pred=torch.tensor(2.,requires_grad=True); psi=torch.tensor(3.,requires_grad=True)
    loss=equation47_total(pred,psi,psi,psi,psi,psi,{'SOC':.15,'TR':.25,'PB':.2,'EV':.15,'INC':.05})
    loss.backward(); assert pred.grad is not None and psi.grad is not None and torch.isfinite(psi.grad)
