from datetime import datetime,timezone,timedelta
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pignn_state.state_engine import EVStateEngine

def ev(i='EV1',soc=.5,eligible=True,cap=60,limit=10,cluster='CL1'):
 return {'synthetic_ev_id':i,'battery_capacity_kWh':cap,'initial_session_SOC':soc,'minimum_SOC':.2,'maximum_SOC':.8,'departure_SOC_target':.8,'max_charge_kW':7.2,'max_discharge_kW':6.6,'charge_efficiency':.908,'discharge_efficiency':.9,'V2G_eligible':eligible,'daily_grid_discharge_limit_kWh':limit,'EV_cluster_id':cluster,'home_station_id':'ST1','home_transformer_id':'T1','home_feeder_id':'F1'}
def sess(i='S1',e='EV1',start='2025-01-01T00:00:00+00:00',end='2025-01-01T00:15:00+00:00',bidi=True,assigned=True):
 return {'session_id':i,'synthetic_ev_id':e,'arrival_utc':start,'departure_utc':end,'bidirectional_port_compatible':bidi,'assigned':assigned}
T=datetime(2025,1,1,tzinfo=timezone.utc)
def test_one_charging_ev_expected():
 x=EVStateEngine([ev()]);r=x.step(T,.25,[sess()],{'S1':{'p_charge_grid_kw':7.2}})[0]; assert r['accepted'] and abs(r['soc_after']-.52724)<1e-9 and abs(r['battery_charge_energy_kwh']-1.6344)<1e-9
def test_one_discharging_ev_expected():
 x=EVStateEngine([ev()]);r=x.step(T,.25,[sess()],{'S1':{'p_discharge_grid_kw':6.6}})[0]; assert r['accepted'] and abs(r['soc_after']-.469444444444)<1e-9 and abs(r['battery_withdrawal_energy_kwh']-1.8333333333)<1e-8
def test_disconnected_ev_dispatch_is_not_applied():
 x=EVStateEngine([ev()]);x.step(T,.25,[],{'S1':{'p_charge_grid_kw':7.2}});assert x.states['EV1'].soc==.5 and not x.states['EV1'].connected
def test_partial_overlap_energy_uses_exact_hours():
 x=EVStateEngine([ev()]);r=x.step(T,.25,[sess(start='2025-01-01T00:07:30+00:00')],{'S1':{'p_charge_grid_kw':7.2}})[0];assert abs(r['overlap_hours']-.125)<1e-9 and abs(r['soc_after']-(.5+7.2*.125*.908/60))<1e-9
def test_at_max_soc_charge_rejected_without_clip():
 x=EVStateEngine([ev(soc=.8)]);r=x.step(T,.25,[sess()],{'S1':{'p_charge_grid_kw':1}})[0];assert not r['accepted'] and x.states['EV1'].soc==.8
def test_at_min_soc_discharge_rejected_without_clip():
 x=EVStateEngine([ev(soc=.2)]);r=x.step(T,.25,[sess()],{'S1':{'p_discharge_grid_kw':1}})[0];assert not r['accepted'] and x.states['EV1'].soc==.2
def test_non_v2g_ev_rejects_export():
 x=EVStateEngine([ev(eligible=False)]);r=x.step(T,.25,[sess(bidi=True)],{'S1':{'p_discharge_grid_kw':1}})[0];assert not r['accepted'] and 'eligibility' in r['rejection_reason']
def test_simultaneous_charge_discharge_rejected():
 x=EVStateEngine([ev()]);r=x.step(T,.25,[sess()],{'S1':{'p_charge_grid_kw':1,'p_discharge_grid_kw':1}})[0];assert not r['accepted'] and x.states['EV1'].soc==.5
def test_daily_grid_discharge_limit_enforced():
 x=EVStateEngine([ev(limit=1)]);r=x.step(T,.25,[sess()],{'S1':{'p_discharge_grid_kw':6.6}})[0];assert not r['accepted'] and x.states['EV1'].daily_discharge_grid_kwh==0
def test_departure_shortfall_retained():
 x=EVStateEngine([ev()]);x.step(T,.25,[sess()]);assert x.departures[0]['status']=='departure_target_shortfall' and abs(x.departures[0]['departure_shortfall_battery_kwh']-18)<1e-9
def test_cross_midnight_soc_continuity_and_daily_reset():
 x=EVStateEngine([ev()]);a=datetime(2025,1,1,23,45,tzinfo=timezone.utc);x.step(a,.25,[sess(start='2025-01-01T23:45:00+00:00',end='2025-01-02T00:15:00+00:00')],{'S1':{'p_charge_grid_kw':7.2}});soc=x.states['EV1'].soc;x.states['EV1'].daily_discharge_grid_kwh=4;b=datetime(2025,1,2,0,0,tzinfo=timezone.utc);r=x.step(b,.25,[sess(start='2025-01-01T23:45:00+00:00',end='2025-01-02T00:15:00+00:00')])[0];assert abs(x.states['EV1'].soc-soc)<1e-9 and r['soc_before']==soc and x.states['EV1'].daily_discharge_grid_kwh==0
def test_cluster_energy_conservation_capacity_weighted_soc():
 x=EVStateEngine([ev('EV1',.5,cap=60),ev('EV2',.8,cap=40)]);ss=[sess('S1','EV1'),sess('S2','EV2')];x.step(T,.25,ss);agg=x.cluster_aggregate([dict(s,overlap_hours=.25,interval_start_utc=T.isoformat()) for s in ss],.25)['CL1'];assert agg['aggregate_stored_energy_kWh']==pytest.approx(62) and agg['capacity_weighted_SOC_fraction']==pytest.approx(.62)
import pytest
