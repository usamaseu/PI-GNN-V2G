"""Stateful individual-EV SOC engine. All initial SOC values remain provisional assumptions."""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Mapping, Sequence
import math

@dataclass
class EVState:
    ev_id: str
    capacity_kwh: float
    soc: float
    soc_origin: str
    soc_measured: bool
    soc_min: float
    soc_max: float
    departure_target: float
    p_charge_max_kw: float
    p_discharge_max_kw: float
    eta_charge: float
    eta_discharge: float
    v2g_eligible: bool
    daily_discharge_limit_kwh: float
    cluster_id: str
    station_id: str
    transformer_id: str
    feeder_id: str
    daily_discharge_grid_kwh: float = 0.0
    cumulative_charge_grid_kwh: float = 0.0
    cumulative_discharge_grid_kwh: float = 0.0
    cumulative_charge_battery_kwh: float = 0.0
    cumulative_discharge_battery_kwh: float = 0.0
    connected: bool = False
    active_session_id: str | None = None
    active_arrival_utc: str | None = None
    active_departure_utc: str | None = None
    session_feasibility_status: str = 'not_yet_active_in_simulation'
    last_p_charge_grid_kw: float = 0.0
    last_p_discharge_grid_kw: float = 0.0
    last_update_utc: str | None = None
    daily_reset_utc_date: str | None = None

class EVStateEngine:
    """Applies Eq.8 with exact overlap hours; invalid actions are rejected, never SOC-clipped."""
    def __init__(self, fleet_records: Sequence[Mapping]):
        self.states: dict[str,EVState]={}
        for r in fleet_records:
            ev=str(r['synthetic_ev_id']); init=float(r['initial_session_SOC'])
            cap=float(r['battery_capacity_kWh'])
            if cap<=0 or not 0<=init<=1: raise ValueError(f'invalid battery/SOC for {ev}')
            self.states[ev]=EVState(ev,cap,init,'provisional_initial_session_SOC_assumption',False,
                float(r['minimum_SOC']),float(r['maximum_SOC']),float(r['departure_SOC_target']),
                float(r['max_charge_kW']),float(r['max_discharge_kW']),float(r['charge_efficiency']),
                float(r['discharge_efficiency']),bool(r['V2G_eligible']),float(r['daily_grid_discharge_limit_kWh']),
                str(r['EV_cluster_id']),str(r['home_station_id']),str(r['home_transformer_id']),str(r['home_feeder_id']))
        self.departures=[]; self.rejections=[]; self.conflicts=[]

    def step(self, interval_start: datetime, interval_hours: float, active_sessions: Sequence[Mapping],
             dispatch: Mapping[str,Mapping[str,float]]|None=None):
        if interval_start.tzinfo is None: raise ValueError('interval_start must be timezone-aware')
        if interval_hours<=0: raise ValueError('interval_hours must be positive')
        dispatch=dispatch or {}; start=interval_start.astimezone(timezone.utc); end=start.timestamp()+interval_hours*3600
        day=start.date().isoformat()
        for s in self.states.values():
            if s.daily_reset_utc_date!=day:
                s.daily_discharge_grid_kwh=0.0; s.daily_reset_utc_date=day
            s.connected=False;s.active_session_id=None;s.active_arrival_utc=None;s.active_departure_utc=None;s.last_p_charge_grid_kw=0.;s.last_p_discharge_grid_kw=0.
        by_ev={}
        for row in active_sessions:
            ev=str(row['synthetic_ev_id']); st=self.states[ev]
            a=row['arrival_utc']; b=row['departure_utc']
            a=a if isinstance(a,datetime) else datetime.fromisoformat(str(a).replace('Z','+00:00'))
            b=b if isinstance(b,datetime) else datetime.fromisoformat(str(b).replace('Z','+00:00'))
            overlap=max(0.0,(min(end,b.astimezone(timezone.utc).timestamp())-max(start.timestamp(),a.astimezone(timezone.utc).timestamp()))/3600)
            if not bool(row.get('assigned',True)) or overlap<=0: continue
            if ev not in by_ev: by_ev[ev]=[]
            by_ev[ev].append((row,overlap))
        results=[]
        for ev,items in by_ev.items():
            st=self.states[ev]
            if len(items)>1:
                self.conflicts.append({'ev_id':ev,'interval_start_utc':start.isoformat(),'active_session_ids':'|'.join(str(x[0]['session_id']) for x in items),'reason':'multiple assigned sessions overlap same EV'})
                for row,ov in items: results.append(self._rejected(st,row,ov,'overlapping sessions for same EV'))
                continue
            row,ov=items[0]; sid=str(row['session_id']); st.connected=True; st.active_session_id=sid; st.active_arrival_utc=str(row['arrival_utc']); st.active_departure_utc=str(row['departure_utc']); st.session_feasibility_status='connected_pending_departure'
            req=dispatch.get(sid,{}); pc=float(req.get('p_charge_grid_kw',0.)); pd=float(req.get('p_discharge_grid_kw',0.))
            reason=self._validate(st,row,pc,pd,ov)
            if reason:
                result=self._rejected(st,row,ov,reason,pc,pd); st.session_feasibility_status='dispatch_rejected_or_infeasible'
            else:
                grid_c=pc*ov; grid_d=pd*ov; batt_c=grid_c*st.eta_charge; batt_d=grid_d/st.eta_discharge
                next_soc=st.soc+(batt_c-batt_d)/st.capacity_kwh
                # no clipping: validation rejects a transition outside its bounds
                st.soc=next_soc;st.cumulative_charge_grid_kwh+=grid_c;st.cumulative_discharge_grid_kwh+=grid_d
                st.cumulative_charge_battery_kwh+=batt_c;st.cumulative_discharge_battery_kwh+=batt_d
                st.daily_discharge_grid_kwh+=grid_d;st.last_p_charge_grid_kw=pc;st.last_p_discharge_grid_kw=pd
                st.last_update_utc=start.isoformat()
                result={'session_id':sid,'synthetic_ev_id':ev,'interval_start_utc':start.isoformat(),'overlap_hours':ov,
                    'accepted':True,'rejection_reason':'','p_charge_grid_kw':pc,'p_discharge_grid_kw':pd,
                    'grid_charge_energy_kwh':grid_c,'battery_charge_energy_kwh':batt_c,
                    'grid_discharge_energy_kwh':grid_d,'battery_withdrawal_energy_kwh':batt_d,
                    'soc_before':next_soc-(batt_c-batt_d)/st.capacity_kwh,'soc_after':next_soc,
                    'daily_discharge_grid_kwh':st.daily_discharge_grid_kwh,'cumulative_charge_grid_kwh':st.cumulative_charge_grid_kwh,
                    'cumulative_discharge_grid_kwh':st.cumulative_discharge_grid_kwh}
            results.append(result)
            dep=datetime.fromisoformat(str(row['departure_utc']).replace('Z','+00:00')).astimezone(timezone.utc).timestamp()
            if dep<=end and dep>start.timestamp():
                short=max(0.,(st.departure_target-st.soc)*st.capacity_kwh)
                st.session_feasibility_status='departure_target_met' if short<=1e-9 else 'departure_target_shortfall'
                self.departures.append({'session_id':sid,'synthetic_ev_id':ev,'departure_utc':datetime.fromtimestamp(dep,timezone.utc).isoformat(),
                    'soc_at_departure':st.soc,'target_soc_assumption':st.departure_target,'departure_shortfall_battery_kwh':short,
                    'status':'departure_target_met' if short<=1e-9 else 'departure_target_shortfall','soc_origin':st.soc_origin})
        return results

    def _validate(self,s,row,pc,pd,overlap):
        if pc<0 or pd<0 or not math.isfinite(pc+pd): return 'negative or nonfinite power'
        if pc>0 and pd>0:return 'simultaneous charge and discharge request'
        if pc>s.p_charge_max_kw+1e-9:return 'charging power limit exceeded'
        if pd>s.p_discharge_max_kw+1e-9:return 'discharging power limit exceeded'
        if pd>0 and (not s.v2g_eligible or not bool(row.get('bidirectional_port_compatible',False))):return 'V2G eligibility or port compatibility absent'
        grid_d=pd*overlap
        if s.daily_discharge_grid_kwh+grid_d>s.daily_discharge_limit_kwh+1e-9:return 'daily grid-side discharge limit exceeded'
        soc=s.soc+(pc*overlap*s.eta_charge-pd*overlap/s.eta_discharge)/s.capacity_kwh
        if soc<s.soc_min-1e-9 or soc>s.soc_max+1e-9:return 'SOC bound violation; transition rejected, not clipped'
        return ''

    def _rejected(self,s,row,ov,reason,pc=0.,pd=0.):
        self.rejections.append({'session_id':str(row['session_id']),'synthetic_ev_id':s.ev_id,'reason':reason})
        return {'session_id':str(row['session_id']),'synthetic_ev_id':s.ev_id,'interval_start_utc':'','overlap_hours':ov,
            'accepted':False,'rejection_reason':reason,'p_charge_grid_kw':pc,'p_discharge_grid_kw':pd,
            'grid_charge_energy_kwh':0.,'battery_charge_energy_kwh':0.,'grid_discharge_energy_kwh':0.,'battery_withdrawal_energy_kwh':0.,
            'soc_before':s.soc,'soc_after':s.soc,'daily_discharge_grid_kwh':s.daily_discharge_grid_kwh,
            'cumulative_charge_grid_kwh':s.cumulative_charge_grid_kwh,'cumulative_discharge_grid_kwh':s.cumulative_discharge_grid_kwh}

    def cluster_aggregate(self, active_rows: Sequence[Mapping], interval_hours: float):
        """Capacity-weighted SOC and conserved energy/limits for clusters, from individual state only."""
        by={}
        for row in active_rows:
            ev=str(row['synthetic_ev_id']); s=self.states[ev]
            if not s.connected: continue
            c=s.cluster_id; x=by.setdefault(c,{'cluster_id':c,'connected_EV_count':0,'available_eligible_EV_count':0,
                'bidirectional_eligible_EV_count':0,'aggregate_battery_capacity_kWh':0.,'aggregate_stored_energy_kWh':0.,
                'available_charge_power_kW_interval_average':0.,'available_discharge_power_kW_interval_average':0.,
                'remaining_battery_charge_requirement_kWh':0.,'remaining_grid_charge_requirement_kWh':0.,
                'remaining_connection_duration_hours_sum':0.,'last_realized_charge_power_kW':0.,'last_realized_discharge_power_kW':0.})
            ov=float(row.get('overlap_hours',interval_hours)); x['connected_EV_count']+=1
            x['available_eligible_EV_count']+=int(s.v2g_eligible)
            bidi=bool(row.get('bidirectional_port_compatible',False)) and s.v2g_eligible
            x['bidirectional_eligible_EV_count']+=int(bidi)
            x['aggregate_battery_capacity_kWh']+=s.capacity_kwh;x['aggregate_stored_energy_kWh']+=s.soc*s.capacity_kwh
            x['available_charge_power_kW_interval_average']+=s.p_charge_max_kw*ov/interval_hours
            if bidi:x['available_discharge_power_kW_interval_average']+=s.p_discharge_max_kw*ov/interval_hours
            batt_need=max(0.,(s.departure_target-s.soc)*s.capacity_kwh)
            x['remaining_battery_charge_requirement_kWh']+=batt_need
            x['remaining_grid_charge_requirement_kWh']+=batt_need/s.eta_charge
            x['remaining_connection_duration_hours_sum']+=max(0.,(datetime.fromisoformat(str(row['departure_utc']).replace('Z','+00:00')).timestamp()-datetime.fromisoformat(str(row['interval_start_utc']).replace('Z','+00:00')).timestamp())/3600) if row.get('interval_start_utc') else 0.
            x['last_realized_charge_power_kW']+=s.last_p_charge_grid_kw*ov/interval_hours
            x['last_realized_discharge_power_kW']+=s.last_p_discharge_grid_kw*ov/interval_hours
        for x in by.values():x['capacity_weighted_SOC_fraction']=x['aggregate_stored_energy_kWh']/x['aggregate_battery_capacity_kWh'] if x['aggregate_battery_capacity_kWh'] else None
        return by
