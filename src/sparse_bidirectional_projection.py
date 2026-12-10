"""Sparse MILP projection candidate; this is a reconstruction, not a source-specified solver."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix

@dataclass
class ProjectionInput:
    initial_soc: np.ndarray          # [N]
    capacity_kwh: np.ndarray         # [N]
    eta_charge: np.ndarray           # [N]
    eta_discharge: np.ndarray       # [N]
    p_charge_max_kw: np.ndarray      # [N]
    p_discharge_max_kw: np.ndarray   # [N]
    connected: np.ndarray            # bool [N,T]
    v2g_eligible: np.ndarray         # bool [N]
    overlap_h: np.ndarray             # [N,T]
    soc_min: np.ndarray               # [N]
    soc_max: np.ndarray               # [N]
    soc_target: np.ndarray            # [N]
    daily_discharge_kwh: np.ndarray   # [N]
    transformer_index: np.ndarray     # [N]
    transformer_net_import_limit_kw: np.ndarray # [K,T]
    request_charge_weight: np.ndarray # [N,T]
    request_discharge_weight: np.ndarray # [N,T]
    station_index: np.ndarray         # [N]
    station_port_count: np.ndarray    # [Kstation]

def solve_sparse_projection(x: ProjectionInput, mip_gap=1e-8, time_limit=60):
    N,T=x.connected.shape; M=N*T; K=x.transformer_net_import_limit_kw.shape[0]
    if x.overlap_h.shape!=(N,T): raise ValueError('overlap shape mismatch')
    # Fixed requested assignment must already satisfy physical connector occupancy.
    for s in range(len(x.station_port_count)):
        count=(x.connected[x.station_index==s]).sum(axis=0)
        if np.any(count>x.station_port_count[s]): raise ValueError(f'port occupancy exceeds station {s}')
    # Variable blocks: pch,pdis,y_ch,y_dis,SOC-after-interval, departure slack.
    off_ch=0; off_dis=M; off_yc=2*M; off_yd=3*M; off_soc=4*M; off_slack=5*M; nv=5*M+N
    def ix(block,i,t=0): return block+i*T+t
    c=np.zeros(nv); lb=np.zeros(nv); ub=np.full(nv,np.inf); integ=np.zeros(nv,int)
    ub[off_ch:off_ch+M]=np.repeat(x.p_charge_max_kw,T)*x.connected.reshape(-1)
    ub[off_dis:off_dis+M]=np.repeat(x.p_discharge_max_kw,T)*x.connected.reshape(-1)*np.repeat(x.v2g_eligible,T)
    ub[off_yc:off_yc+M]=x.connected.reshape(-1).astype(float); ub[off_yd:off_yd+M]=(x.connected*x.v2g_eligible[:,None]).reshape(-1).astype(float)
    integ[off_yc:off_yc+M]=1; integ[off_yd:off_yd+M]=1
    for i in range(N):
        for t in range(T):
            c[ix(off_ch,i,t)] = -float(x.request_charge_weight[i,t])
            c[ix(off_dis,i,t)] = -float(x.request_discharge_weight[i,t])
    c[off_slack:]=1e4
    rows=[]; cols=[]; vals=[]; lows=[]; highs=[]
    def add(terms,lo=-np.inf,hi=np.inf):
        r=len(lows)
        for j,v in terms:
            if v: rows.append(r); cols.append(j); vals.append(float(v))
        lows.append(lo); highs.append(hi)
    for i in range(N):
        for t in range(T):
            pch=ix(off_ch,i,t); pdis=ix(off_dis,i,t); yc=ix(off_yc,i,t); yd=ix(off_yd,i,t); soc=ix(off_soc,i,t); h=float(x.overlap_h[i,t]); B=float(x.capacity_kwh[i])
            if B<=0: raise ValueError('capacity must be positive')
            # Individual mode exclusivity and power bounds.
            add([(pch,1),(yc,-float(x.p_charge_max_kw[i]))],hi=0)
            add([(pdis,1),(yd,-float(x.p_discharge_max_kw[i]))],hi=0)
            add([(yc,1),(yd,1)],hi=1)
            # Exact grid-side power SOC update; overlap hours scale energy.
            terms=[(soc,1),(pch,-float(x.eta_charge[i])*h/B),(pdis,h/(float(x.eta_discharge[i])*B))]
            rhs=float(x.initial_soc[i]) if t==0 else 0.0
            if t>0: terms.append((ix(off_soc,i,t-1),-1))
            add(terms,lo=rhs,hi=rhs)
            add([(soc,1)],lo=float(x.soc_min[i]),hi=float(x.soc_max[i]))
        # One daily battery-side discharge limit per EV.
        add([(ix(off_dis,i,t),float(x.overlap_h[i,t])/float(x.eta_discharge[i])) for t in range(T)],hi=float(x.daily_discharge_kwh[i]))
        # Departure slack satisfies target without hiding the unmet requirement.
        add([(ix(off_soc,i,T-1),1),(off_slack+i,1)],lo=float(x.soc_target[i]))
    # Shared transformer import limits at every interval.
    for k in range(K):
        for t in range(T):
            terms=[]
            for i in np.where(x.transformer_index==k)[0]: terms.extend([(ix(off_ch,int(i),t),1),(ix(off_dis,int(i),t),-1)])
            add(terms,hi=float(x.transformer_net_import_limit_kw[k,t]))
    A=coo_matrix((vals,(rows,cols)),shape=(len(lows),nv)).tocsr()
    res=milp(c,integrality=integ,bounds=Bounds(lb,ub),constraints=LinearConstraint(A,np.array(lows),np.array(highs)),options={'mip_rel_gap':mip_gap,'time_limit':time_limit})
    if res.x is None: return {'status':res.message,'success':False,'objective':None,'variables':None,'constraint_count':len(lows),'variable_count':nv,'nnz':A.nnz}
    z=res.x
    return {'status':res.message,'success':bool(res.success),'objective':float(res.fun),'p_charge_kw':z[off_ch:off_ch+M].reshape(N,T),'p_discharge_kw':z[off_dis:off_dis+M].reshape(N,T),'charge_mode':np.rint(z[off_yc:off_yc+M]).reshape(N,T),'discharge_mode':np.rint(z[off_yd:off_yd+M]).reshape(N,T),'soc_after':z[off_soc:off_soc+M].reshape(N,T),'departure_slack':z[off_slack:],'constraint_count':len(lows),'variable_count':nv,'nnz':A.nnz}
