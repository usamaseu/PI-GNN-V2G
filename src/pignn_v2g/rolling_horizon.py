from dataclasses import dataclass

@dataclass
class EVState:
    soc: object
    discharged_grid_kwh: object
    soh_loss: object

def step_state(state,pch_grid,pdis_grid,dt,capacity,eta_c,eta_d,deg_loss):
    from .ev_physics import battery_soc_step
    soc=battery_soc_step(state.soc,pch_grid,pdis_grid,dt,capacity,eta_c,eta_d)
    return EVState(soc,state.discharged_grid_kwh+pdis_grid*dt,state.soh_loss+deg_loss)

def run_policy_step(graph_state,model,projector,update_fn):
    raw=model(graph_state); dispatch=projector(raw,graph_state); return update_fn(graph_state,dispatch)
