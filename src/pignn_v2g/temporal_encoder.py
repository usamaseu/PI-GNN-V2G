import torch
from torch import nn

class ManuscriptTemporalEncoding(nn.Module):
    """Eq.32: sin/cos daily and weekly periods; periods are proposed 24/168 h."""
    def __init__(self, daily_period_hours=24.0, weekly_period_hours=168.0):
        super().__init__(); self.daily_period_hours=daily_period_hours; self.weekly_period_hours=weekly_period_hours
    def forward(self, time_hours, weekday_index=None):
        device=time_hours.device if isinstance(time_hours,torch.Tensor) else None
        t=torch.as_tensor(time_hours,dtype=torch.float32,device=device)
        if weekday_index is None: week_t=t
        else: week_t=torch.as_tensor(weekday_index,dtype=torch.float32,device=t.device)*24.0+t
        d=2*torch.pi*t/self.daily_period_hours; w=2*torch.pi*week_t/self.weekly_period_hours
        return torch.stack((torch.sin(d),torch.cos(d),torch.sin(w),torch.cos(w)),dim=-1)
