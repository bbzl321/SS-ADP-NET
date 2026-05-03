import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class SSADPAdapter(nn.Module):
    """
    Single ADP step: (y_l, y_aux_l, y_{l+1}) -> (y^p_{l+1}, y'_{l+1}, L_{j,k})
    Uses a bottleneck MLP. Target is stop-gradient (detach).
    """

    def __init__(self, main_dim: int, aux_dim: int, bottleneck: int, is_last: bool = False):
        super().__init__()
        self.is_last = is_last
        concat_dim = main_dim + aux_dim
        self.down = nn.Linear(concat_dim, bottleneck, bias=True)
        self.act  = nn.GELU()
        self.pred_head = nn.Linear(bottleneck, main_dim, bias=True)
        self.aux_head  = None if is_last else nn.Linear(bottleneck, aux_dim, bias=True)
        self._init_weights()

    def _init_weights(self):
        nn.init.kaiming_normal_(self.down.weight, nonlinearity="relu")
        nn.init.zeros_(self.down.bias)
        nn.init.normal_(self.pred_head.weight, std=0.02)
        nn.init.zeros_(self.pred_head.bias)
        if self.aux_head is not None:
            nn.init.normal_(self.aux_head.weight, std=0.02)
            nn.init.zeros_(self.aux_head.bias)

    def forward(
        self,
        y_l:     torch.Tensor,
        y_aux_l: torch.Tensor,
        y_next:  torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        z = torch.cat([y_l, y_aux_l], dim=-1)
        u = self.act(self.down(z))
        y_pred = self.pred_head(u)

        target = y_next.detach()  # stop-gradient
        loss = F.mse_loss(y_pred, target)

        y_aux_next = self.aux_head(u) if self.aux_head is not None else None
        return y_pred, y_aux_next, loss
