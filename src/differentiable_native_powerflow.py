"""Differentiable sparse current-injection power-flow approximation from native pandapower PPC.

The PPC branch matrix is generated from the preserved MV4.101 pandapower network.
Closed bus-bus switches are fused by pandapower's converter; off-nominal taps and
branch impedances are carried through its PPC conversion. A damped unrolled
current-injection iteration handles the one meshed energized component. It is an
approximation, not a substitute for pandapower AC power flow.
"""
from __future__ import annotations
import numpy as np
import torch
import scipy.sparse as sp
import scipy.sparse.linalg as spla


class _SparseImplicitSolve(torch.autograd.Function):
    """Sparse A x=b with an implicit, exact RHS gradient and fixed A."""
    @staticmethod
    def forward(ctx, rhs, lu):
        ctx.lu = lu
        x = lu.solve(rhs.detach().resolve_conj().cpu().numpy(), trans="N")
        return torch.as_tensor(x, dtype=rhs.dtype, device=rhs.device)

    @staticmethod
    def backward(ctx, grad_output):
        grad = ctx.lu.solve(grad_output.detach().resolve_conj().cpu().numpy(), trans="H")
        return torch.as_tensor(grad, dtype=grad_output.dtype, device=grad_output.device), None

BASE_KV=9
GS=4
BS=5
BUS_TYPE=1
REF=3
F_BUS,T_BUS,BR_R,BR_X,BR_B,RATE_A,TAP,SHIFT,BR_STATUS=0,1,2,3,4,5,8,9,10

class SparseNativePowerFlow:
    def __init__(self, ppc, net, bus_lookup, base_mva=None, device="cuda:0"):
        self.base_mva=float(ppc["baseMVA"] if base_mva is None else base_mva)
        self.device=torch.device(device if device.startswith("cuda") and torch.cuda.is_available() else "cpu")
        bus=np.asarray(ppc["bus"]); branch=np.asarray(ppc["branch"]); n=len(bus); m=len(branch)
        f=branch[:,F_BUS].astype(np.int64); t=branch[:,T_BUS].astype(np.int64)
        r=branch[:,BR_R]; x=branch[:,BR_X]; b=branch[:,BR_B]
        status=branch[:,BR_STATUS]
        tap=branch[:,TAP].copy(); tap[tap==0]=1.0
        tap=tap*np.exp(1j*np.deg2rad(branch[:,SHIFT]))
        z=r+1j*x
        if np.any(np.abs(z[status!=0])<1e-14): raise ValueError("Zero series impedance branch in PPC model")
        y=np.zeros(m,dtype=np.complex128);y[status!=0]=1/z[status!=0]
        half_shunt=1j*b/2
        yff=np.zeros(m,dtype=np.complex128);yft=np.zeros(m,dtype=np.complex128)
        ytf=np.zeros(m,dtype=np.complex128);ytt=np.zeros(m,dtype=np.complex128)
        yff[status!=0]=(y[status!=0]+half_shunt[status!=0])/(tap[status!=0]*np.conj(tap[status!=0]))
        yft[status!=0]=-y[status!=0]/np.conj(tap[status!=0])
        ytf[status!=0]=-y[status!=0]/tap[status!=0]
        ytt[status!=0]=y[status!=0]+half_shunt[status!=0]
        rows=np.concatenate([f,t,f,t,np.arange(n)])
        cols=np.concatenate([f,t,t,f,np.arange(n)])
        vals=np.concatenate([yff,ytt,yft,ytf,(bus[:,GS]+1j*bus[:,BS])/self.base_mva])
        # Assign native transformer core losses to the HV-side node as a shunt G.
        # PPC series branches preserve vkr/vk and tap settings; pfe is not represented
        # in PPC bus GS for this conversion, so this explicit native parameter is needed.
        tr_start,tr_end=net._pd2ppc_lookups["branch"]["trafo"]
        self.trafo_slice=(int(tr_start),int(tr_end))
        lookup=np.asarray(bus_lookup,dtype=np.int64)
        pfe_by_ppc=np.zeros(n,dtype=np.float64)
        for idx,tr in net.trafo.iterrows():
            if not bool(tr.in_service): continue
            orig_hv=int(tr.hv_bus); pidx=int(lookup[orig_hv])
            if 0<=pidx<n: pfe_by_ppc[pidx]+=float(tr.pfe_kw)/1000.0/self.base_mva
        self.pfe_by_ppc_mw = pfe_by_ppc * self.base_mva
        rows=np.concatenate([rows,np.arange(n)]);cols=np.concatenate([cols,np.arange(n)]);vals=np.concatenate([vals,pfe_by_ppc.astype(np.complex128)])
        ij=torch.as_tensor(np.stack([rows,cols]),dtype=torch.long,device=self.device)
        vv=torch.as_tensor(vals,dtype=torch.complex128,device=self.device)
        self.Y=torch.sparse_coo_tensor(ij,vv,(n,n),device=self.device).coalesce()
        self.n=n; self.m=m
        self.diag_np=np.zeros(n,dtype=np.complex128)
        np.add.at(self.diag_np,rows[rows==cols],vals[rows==cols])
        # Use coalesced diagonal for exact sparse representation.
        c=self.Y.indices().cpu().numpy();v=self.Y.values().cpu().numpy()
        self.diag_np[:]=0
        mask=c[0]==c[1];np.add.at(self.diag_np,c[0,mask],v[mask])
        if np.any(np.abs(self.diag_np)<1e-14): raise ValueError("Zero diagonal in native admittance model")
        self.diag=torch.as_tensor(self.diag_np,dtype=torch.complex128,device=self.device)
        offmask=(c[0]!=c[1])
        oij=torch.as_tensor(c[:,offmask],dtype=torch.long,device=self.device)
        ov=torch.as_tensor(v[offmask],dtype=torch.complex128,device=self.device)
        self.Yoff=torch.sparse_coo_tensor(oij,ov,(n,n),device=self.device).coalesce()
        self.f=torch.as_tensor(f,dtype=torch.long,device=self.device);self.t=torch.as_tensor(t,dtype=torch.long,device=self.device)
        self.yff=torch.as_tensor(yff,dtype=torch.complex128,device=self.device);self.yft=torch.as_tensor(yft,dtype=torch.complex128,device=self.device)
        self.ytf=torch.as_tensor(ytf,dtype=torch.complex128,device=self.device);self.ytt=torch.as_tensor(ytt,dtype=torch.complex128,device=self.device)
        self.r=torch.as_tensor(r,dtype=torch.float64,device=self.device);self.basekv=torch.as_tensor(bus[:,BASE_KV],dtype=torch.float64,device=self.device)
        btype=bus[:,BUS_TYPE].astype(int); refs=np.flatnonzero(btype==REF)
        if len(refs)!=1: raise ValueError(f"Expected one reference bus, found {len(refs)}")
        self.slack=int(refs[0]);self.bus_types=torch.as_tensor(btype,device=self.device)
        self.bus_lookup=lookup
        eg=net.ext_grid[net.ext_grid.in_service.astype(bool)]
        if len(eg)!=1: raise ValueError(f"Expected one in-service external grid, found {len(eg)}")
        self.slack_vm=float(eg.iloc[0].vm_pu);self.slack_va=float(eg.iloc[0].va_degree)
        self.rate_a=torch.as_tensor(branch[:,RATE_A],dtype=torch.float64,device=self.device)
        self.line_slice=tuple(map(int,net._pd2ppc_lookups["branch"]["line"]))
        self.branch_status=torch.as_tensor(status,dtype=torch.float64,device=self.device)
        self.pfe_total=float(net.trafo.loc[net.trafo.in_service.astype(bool),"pfe_kw"].sum()/1000)
        self.branch_types=np.array(["line"]*self.line_slice[1]+["trafo"]*(self.trafo_slice[1]-self.trafo_slice[0]))
        self.vm0=torch.as_tensor(bus[:,7],dtype=torch.float64,device=self.device)
        self.va0=torch.as_tensor(bus[:,8],dtype=torch.float64,device=self.device)
        self.vbase=self.vm0*torch.exp(1j*torch.deg2rad(self.va0))
        # Keep the actual sparse network matrix for a stable, differentiable
        # first-order current-injection approximation. The nonlinear Picard
        # iteration above is retained as a diagnostic only.
        self.Y_scipy = sp.coo_matrix((v, (c[0], c[1])), shape=(n, n)).tocsc()
        self.non_slack = np.asarray([i for i in range(n) if i != self.slack], dtype=np.int64)
        self._Yll_lu = spla.splu(self.Y_scipy[self.non_slack, :][:, self.non_slack].tocsc())
        vslack0 = self.slack_vm * np.exp(1j * np.deg2rad(self.slack_va))
        rhs0 = -self.Y_scipy[self.non_slack, self.slack].toarray().reshape(-1) * vslack0
        v0 = np.empty(n, dtype=np.complex128); v0[self.slack] = vslack0
        v0[self.non_slack] = self._Yll_lu.solve(rhs0)
        self.v0 = torch.as_tensor(v0, dtype=torch.complex128, device=self.device)
        self.non_slack_t = torch.as_tensor(self.non_slack, dtype=torch.long, device=self.device)
        self.slack_t = torch.as_tensor([self.slack], dtype=torch.long, device=self.device)

    def solve_linearized(self, p_inj_mw, q_inj_mvar):
        """Sparse first-order voltage response around the no-load network state.

        Injections are positive for generation and expressed in MW/Mvar at PPC
        buses. This is a differentiable approximation, not nonlinear AC PF.
        The sparse Jacobian is held fixed; gradients propagate through S/V0 and
        the implicit sparse solve with respect to the injections.
        """
        p = torch.as_tensor(p_inj_mw, dtype=torch.float64, device=self.device)
        q = torch.as_tensor(q_inj_mvar, dtype=torch.float64, device=self.device)
        if p.shape != (self.n,) or q.shape != (self.n,):
            raise ValueError("Injection vectors must match PPC bus count")
        s = (p + 1j*q) / self.base_mva
        rhs = torch.conj(s[self.non_slack_t] / self.v0[self.non_slack_t])
        dv = _SparseImplicitSolve.apply(rhs, self._Yll_lu)
        v = self.v0.clone().index_copy(0, self.non_slack_t, self.v0[self.non_slack_t] + dv)
        yv = torch.sparse.mm(self.Y, v[:, None]).squeeze(-1)
        sbus = v * torch.conj(yv) * self.base_mva
        vf, vt = v[self.f], v[self.t]
        iff = self.yff*vf + self.yft*vt
        itf = self.ytf*vf + self.ytt*vt
        sf = vf*torch.conj(iff)*self.base_mva
        st = vt*torch.conj(itf)*self.base_mva
        branch_loss = (sf+st).real*self.branch_status
        a,b = self.line_slice
        line_loss = branch_loss[a:b].sum()
        pfe_loss=(torch.as_tensor(self.pfe_by_ppc_mw,dtype=torch.float64,device=self.device)*torch.square(torch.abs(v))).sum()
        trafo_loss = branch_loss[self.trafo_slice[0]:self.trafo_slice[1]].sum()+pfe_loss
        return {"V":v,"Sbus_MVA":sbus,"If_pu":iff,"It_pu":itf,"Sf_MVA":sf,"St_MVA":st,
                "branch_loss_MW":branch_loss,"line_loss_MW":line_loss,"transformer_loss_MW":trafo_loss,
                "total_branch_loss_MW":branch_loss.sum()+pfe_loss,"slack_injection_MVA":sbus[self.slack],
                "iterations":1,"max_delta_v":float(torch.max(torch.abs(dv)).detach().cpu()),"converged":True,
                "solver_mode":"sparse_linearized_implicit_current_injection","approximation_order":1}

    def solve_sparse_fixedpoint(self, p_inj_mw, q_inj_mvar, max_iter=30, damping=0.5, tol=1e-8):
        """Differentiable sparse current-injection fixed-point AC approximation.

        The fixed sparse admittance matrix is solved directly at each correction,
        avoiding the unstable diagonal/Jacobi update used by ``solve``. This is
        a nonlinear constant-power current-injection iteration and must still be
        compared with pandapower AC results; ``converged`` here denotes only its
        voltage-iterate tolerance.
        """
        p=torch.as_tensor(p_inj_mw,dtype=torch.float64,device=self.device)
        q=torch.as_tensor(q_inj_mvar,dtype=torch.float64,device=self.device)
        if p.shape!=(self.n,) or q.shape!=(self.n,): raise ValueError("Injection vectors must match PPC bus count")
        s=(p+1j*q)/self.base_mva
        v=self.v0.clone();converged=False;err=float("inf")
        for it in range(1,max_iter+1):
            rhs=torch.conj(s[self.non_slack_t]/v[self.non_slack_t])
            dv=_SparseImplicitSolve.apply(rhs,self._Yll_lu)
            vcalc=self.v0.clone().index_copy(0,self.non_slack_t,self.v0[self.non_slack_t]+dv)
            vnew=(1.0-damping)*v+damping*vcalc
            err=float(torch.max(torch.abs(vnew-v)).detach().cpu())
            v=vnew
            if err<tol: converged=True;break
        yv=torch.sparse.mm(self.Y,v[:,None]).squeeze(-1);sbus=v*torch.conj(yv)*self.base_mva
        vf,vt=v[self.f],v[self.t];iff=self.yff*vf+self.yft*vt;itf=self.ytf*vf+self.ytt*vt
        sf=vf*torch.conj(iff)*self.base_mva;st=vt*torch.conj(itf)*self.base_mva
        branch_loss=(sf+st).real*self.branch_status;a,b=self.line_slice;line_loss=branch_loss[a:b].sum()
        pfe_loss=(torch.as_tensor(self.pfe_by_ppc_mw,dtype=torch.float64,device=self.device)*torch.square(torch.abs(v))).sum()
        trafo_loss=branch_loss[self.trafo_slice[0]:self.trafo_slice[1]].sum()+pfe_loss
        return {"V":v,"Sbus_MVA":sbus,"If_pu":iff,"It_pu":itf,"Sf_MVA":sf,"St_MVA":st,
                "branch_loss_MW":branch_loss,"line_loss_MW":line_loss,"transformer_loss_MW":trafo_loss,
                "total_branch_loss_MW":branch_loss.sum()+pfe_loss,"slack_injection_MVA":sbus[self.slack],
                "iterations":it,"max_delta_v":err,"converged":converged,
                "solver_mode":"sparse_direct_current_injection_fixedpoint"}

    def solve(self, p_inj_mw, q_inj_mvar, max_iter=300, damping=0.5, tol=2e-7):
        """Positive injections mean generation; inputs are PPC bus arrays in MW/Mvar."""
        p=torch.as_tensor(p_inj_mw,dtype=torch.float64,device=self.device)
        q=torch.as_tensor(q_inj_mvar,dtype=torch.float64,device=self.device)
        if p.shape!=(self.n,) or q.shape!=(self.n,): raise ValueError("Injection vectors must match PPC bus count")
        s=(p+1j*q)/self.base_mva
        va=float(np.deg2rad(self.slack_va));vslack=self.slack_vm*np.exp(1j*va)
        v=self.vbase.to(torch.complex128).clone();v=v*0+1.0+0.0j
        vsl=torch.as_tensor(vslack,dtype=torch.complex128,device=self.device)
        v=torch.where(torch.arange(self.n,device=self.device)==self.slack,vsl,v)
        converged=False;err=float("inf")
        for it in range(1,max_iter+1):
            iinj=torch.conj(s/v)
            yoffv=torch.sparse.mm(self.Yoff,v[:,None]).squeeze(-1)
            calc=(iinj-yoffv)/self.diag
            calc=torch.where(torch.arange(self.n,device=self.device)==self.slack,vsl,calc)
            vnew=(1.0-damping)*v+damping*calc
            vnew=torch.where(torch.arange(self.n,device=self.device)==self.slack,vsl,vnew)
            err=float(torch.max(torch.abs(vnew-v)).detach())
            v=vnew
            if err<tol: converged=True;break
        yv=torch.sparse.mm(self.Y,v[:,None]).squeeze(-1)
        sbus=v*torch.conj(yv)*self.base_mva
        vf=v[self.f];vt=v[self.t]
        iff=self.yff*vf+self.yft*vt; itf=self.ytf*vf+self.ytt*vt
        sf=vf*torch.conj(iff)*self.base_mva;st=vt*torch.conj(itf)*self.base_mva
        branch_loss=(sf+st).real*self.branch_status
        a,b=self.line_slice
        line_loss=branch_loss[a:b].sum()
        # Per-transformer no-load iron losses are represented by the Ybus shunt G.
        # Add their native pfe to transformer loss reporting; Ybus voltage affects Pslack.
        pfe_loss=(torch.as_tensor(self.pfe_by_ppc_mw,dtype=torch.float64,device=self.device)*torch.square(torch.abs(v))).sum()
        trafo_loss=branch_loss[self.trafo_slice[0]:self.trafo_slice[1]].sum()+pfe_loss
        return {"V":v,"Sbus_MVA":sbus,"If_pu":iff,"It_pu":itf,"Sf_MVA":sf,"St_MVA":st,
                "branch_loss_MW":branch_loss,"line_loss_MW":line_loss,"transformer_loss_MW":trafo_loss,
                "total_branch_loss_MW":branch_loss.sum()+pfe_loss,"slack_injection_MVA":sbus[self.slack],
                "iterations":it,"max_delta_v":err,"converged":converged}

