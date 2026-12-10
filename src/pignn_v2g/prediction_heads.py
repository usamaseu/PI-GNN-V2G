from torch import nn
import torch

def bound_predicted_powers(p_ch_tilde,p_dis_tilde,z,p_ch_max,p_dis_max):
    return z*p_ch_max*torch.sigmoid(p_ch_tilde),z*p_dis_max*torch.sigmoid(p_dis_tilde)

def select_action(p_ch,p_dis):
    ch=(p_ch>0)&(p_dis==0); dis=(p_dis>0)&(p_ch==0)
    return torch.where(ch,torch.ones_like(p_ch,dtype=torch.int64),torch.where(dis,torch.full_like(p_ch,2,dtype=torch.int64),torch.zeros_like(p_ch,dtype=torch.int64)))

class PredictionHeads(nn.Module):
    def __init__(self,hidden=128):
        super().__init__(); self.charge=nn.Linear(hidden,1); self.discharge=nn.Linear(hidden,1); self.transformer=nn.Linear(hidden,1); self.overload=nn.Linear(hidden,1); self.incentive=nn.Linear(hidden,1)
    def forward(self,x): return {'p_charge_raw':self.charge(x).squeeze(-1),'p_discharge_raw':self.discharge(x).squeeze(-1),'transformer_loading_raw':self.transformer(x).squeeze(-1),'overload_raw':self.overload(x).squeeze(-1),'incentive_raw':self.incentive(x).squeeze(-1)}
