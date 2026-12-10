"""SLSQP reconstruction candidate for the incompletely specified Eq.46 projection."""
import numpy as np
from scipy.optimize import minimize

def project_shared_transformers(pch_raw,pdis_raw,availability,eligible,capacity_kwh,soc0,dt_h,pch_max,pdis_max,eta_ch,eta_dis,soc_min,soc_max,soc_depart,daily_discharge_limit,transformer_index,transformer_capacity_kw,base_load_kw=None,renewable_kw=None,incentives_raw=None,incentive_budget=np.inf,grid_limit_kw=None,generation_kw=None,loss_kw=None,incentive_rate_usd_per_kwh=None,ftol=1e-9,maxiter=1000):
    pch_raw=np.asarray(pch_raw,float); pdis_raw=np.asarray(pdis_raw,float); z=np.asarray(availability,float); elig=np.asarray(eligible,float); n,T=pch_raw.shape
    # Candidate preserves one action direction per EV/interval based on raw score; avoids bilinear exclusivity.
    charge_dir=pch_raw>=pdis_raw; balance_enabled=grid_limit_kw is not None; nvar=2*n*T+(T if balance_enabled else 0)
    x0=np.r_[np.clip(pch_raw,0,pch_max*z).ravel(),np.clip(pdis_raw,0,pdis_max*z*elig).ravel(),np.zeros(T) if balance_enabled else []]
    lb=np.r_[np.zeros(2*n*T),np.full(T,-float(grid_limit_kw)) if balance_enabled else []]; ub=np.r_[np.where(charge_dir,pch_max*z,0).ravel(),np.where(~charge_dir,pdis_max*z*elig,0).ravel(),np.full(T,float(grid_limit_kw)) if balance_enabled else []]
    base=np.zeros((len(transformer_capacity_kw),T)) if base_load_kw is None else np.asarray(base_load_kw,float)
    renewable=np.zeros_like(base) if renewable_kw is None else np.asarray(renewable_kw,float)
    ti=np.asarray(transformer_index,int); caps=np.asarray(transformer_capacity_kw,float)
    if ti.shape!=(n,) or np.any(caps<=0): raise ValueError('Invalid transformer assignment/capacity')
    def unpack(x): return x[:n*T].reshape(n,T),x[n*T:2*n*T].reshape(n,T),x[2*n*T:] if balance_enabled else None
    def soc_curve(ch,ds): return np.cumsum((eta_ch*ch-ds/eta_dis)*dt_h/np.asarray(capacity_kwh)[:,None],axis=1)+np.asarray(soc0)[:,None]
    def objective(x):
        ch,ds,grid=unpack(x); val=float(np.square(ch-pch_raw).sum()+np.square(ds-pdis_raw).sum())
        if balance_enabled: val+=1e-6*float(np.square(grid).sum())
        return val
    def c_soc(x):
        ch,ds,_=unpack(x); s=soc_curve(ch,ds); return np.r_[s.ravel()-soc_min,(soc_max-s).ravel(),s[:,-1]-np.asarray(soc_depart)]
    def c_daily(x):
        _,ds,_=unpack(x); return np.asarray(daily_discharge_limit)-ds.sum(axis=1)*dt_h
    def c_transformer(x):
        ch,ds,_=unpack(x); load=base-renewable
        for i in range(n): load[ti[i]]+=ch[i]-ds[i]
        return (caps[:,None]-load).ravel()
    constraints=[{'type':'ineq','fun':c_soc},{'type':'ineq','fun':c_daily},{'type':'ineq','fun':c_transformer}]
    gen=np.zeros(T) if generation_kw is None else np.broadcast_to(np.asarray(generation_kw,float),(T,)); loss=np.zeros(T) if loss_kw is None else np.broadcast_to(np.asarray(loss_kw,float),(T,))
    if balance_enabled:
        constraints.append({'type':'eq','fun':lambda x: unpack(x)[2]+renewable.sum(axis=0)+gen+unpack(x)[1].sum(axis=0)-base.sum(axis=0)-unpack(x)[0].sum(axis=0)-loss})
    if incentive_rate_usd_per_kwh is not None:
        rate=np.broadcast_to(np.asarray(incentive_rate_usd_per_kwh,float),(n,))
        constraints.append({'type':'ineq','fun':lambda x: incentive_budget-np.sum(rate[:,None]*unpack(x)[1]*dt_h)})
    elif incentives_raw is not None:
        # Explicitly flagged legacy unlinked budget proxy; not suitable for realized-payment reporting.
        raw=np.asarray(incentives_raw,float); constraints.append({'type':'ineq','fun':lambda x:float(incentive_budget-raw.sum())})
    res=minimize(objective,x0,method='SLSQP',bounds=list(zip(lb,ub)),constraints=constraints,options={'ftol':ftol,'maxiter':maxiter,'disp':False})
    ch,ds,grid=unpack(res.x); soc=soc_curve(ch,ds)
    transformer=base-renewable
    for i in range(n): transformer[ti[i]]+=ch[i]-ds[i]
    balance=(grid+renewable.sum(axis=0)+(gen if balance_enabled else 0)+ds.sum(axis=0)-base.sum(axis=0)-ch.sum(axis=0)-loss) if balance_enabled else None
    inc_spend=float(np.sum(np.asarray(incentive_rate_usd_per_kwh)[:,None]*ds*dt_h)) if incentive_rate_usd_per_kwh is not None else None
    violations={'soc_lower':float(max(0,soc_min-soc.min())),'soc_upper':float(max(0,soc.max()-soc_max)),'departure':float(max(0,(np.asarray(soc_depart)-soc[:,-1]).max())),'daily_discharge_kwh':float(max(0,(ds.sum(axis=1)*dt_h-np.asarray(daily_discharge_limit)).max())),'transformer_kw':float(max(0,(transformer-caps[:,None]).max())),'power_balance_abs_kw':float(np.abs(balance).max()) if balance is not None else None,'incentive_budget_usd':max(0.,inc_spend-incentive_budget) if inc_spend is not None else None,'solver_success':bool(res.success),'solver_message':str(res.message),'objective':float(res.fun)}
    return {'p_charge':ch,'p_discharge':ds,'soc':soc,'transformer_active_load_kw':transformer,'grid_power_kw':grid,'incentive_spend_usd':inc_spend,'violations':violations,'raw_action_direction':charge_dir,'iterations':int(res.nit),'solver':'scipy.optimize.SLSQP; reconstructed candidate, not original author solver'}
