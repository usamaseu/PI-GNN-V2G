import torch
from pignn_v2g.ev_physics import battery_soc_step
from pignn_v2g.grid_physics import power_balance_residual, transformer_overload
from pignn_v2g.battery_degradation import cycle_soh_loss_literal, calendar_soh_loss, degradation_cost
from pignn_v2g.feasibility_projection import project_individual_power
from pignn_v2g.temporal_encoder import ManuscriptTemporalEncoding

def test_soc_energy_boundary():
    s=battery_soc_step(torch.tensor([.5]),torch.tensor([7.2]),torch.tensor([0.]),.25,60.)
    assert torch.allclose(s,torch.tensor([.52724]),atol=1e-5)

def test_soc_grid_discharge_efficiency():
    s=battery_soc_step(torch.tensor([.5]),torch.tensor([0.]),torch.tensor([6.6]),.25,60.)
    assert torch.allclose(s,torch.tensor([.46944444]),atol=1e-6)

def test_cycle_zero_discharge():
    loss=cycle_soh_loss_literal(.001,torch.tensor([.5]),.5,.03,torch.tensor([30.]),30.,torch.tensor([0.]),60.,.25)
    assert loss.item()==0

def test_calendar_at_reference():
    assert torch.allclose(calendar_soh_loss(1e-6,.035,torch.tensor([30.]),30.,1.),torch.tensor([1e-6]))

def test_temperature_sensitivity_sign():
    low=calendar_soh_loss(1e-6,.035,torch.tensor([20.]),30.,1.)
    ref=calendar_soh_loss(1e-6,.035,torch.tensor([30.]),30.,1.)
    high=calendar_soh_loss(1e-6,.035,torch.tensor([40.]),30.,1.)
    assert low.item()<ref.item()<high.item()

def test_zero_calendar_coefficient():
    assert calendar_soh_loss(0.,.035,torch.tensor([45.]),30.,100.).item()==0

def test_cost_units():
    assert abs(degradation_cost(139.,60.,.001)-8.34)<1e-8

def test_power_balance():
    r=power_balance_residual(torch.tensor([5.]),torch.tensor([1.]),torch.tensor([0.]),torch.tensor([2.]),torch.tensor([7.]),torch.tensor([1.]),torch.tensor([0.]))
    assert r.item()==0

def test_overload_apparent_power():
    s,o=transformer_overload(torch.tensor([3.]),torch.tensor([4.]),3.)
    assert s.item()==5 and o.item()==2

def test_projection_respects_box_and_eligibility():
    c,d=project_individual_power(torch.tensor([9.,4.]),torch.tensor([7.,7.]),torch.tensor([1.,1.]),torch.tensor([1.,0.]),7.2,6.6)
    assert torch.all(c<=7.2) and d[1].item()==0 and torch.all(c*d==0)

def test_invalid_capacity_rejected():
    try:
        battery_soc_step(torch.tensor([.5]),torch.tensor([1.]),torch.tensor([0.]),.25,0.)
    except ValueError:
        return
    raise AssertionError('zero battery capacity must be rejected')

def test_time_encoding_periodicity():
    enc=ManuscriptTemporalEncoding()
    daily=enc(torch.tensor([0.,1440.,10080.]))
    weekly=enc(torch.tensor([0.,10080.]))
    assert torch.allclose(daily[0,:2],daily[1,:2],atol=1e-6)
    assert torch.allclose(weekly[0,2:],weekly[1,2:],atol=1e-6)
