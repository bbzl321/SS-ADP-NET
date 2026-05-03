import torch
import torch.nn as nn
from typing import Sequence
from model.ss_adp_adapter import SSADPAdapter


class SSADPSegment(nn.Module):
    """
    Sparse segment covering backbone layers [start, start+depth).
    Initializes auxiliary state from y_start, runs depth ADP steps,
    returns averaged prediction loss weighted by loss_weight.
    """

    def __init__(
        self,
        start:       int,
        depth:       int,
        main_dim:    int,
        aux_dim:     int,
        bottleneck:  int,
        loss_weight: float = 1.0,
    ):
        super().__init__()
        self.start       = start
        self.depth       = depth
        self.loss_weight = loss_weight

        self.init_proj = nn.Linear(main_dim, aux_dim, bias=True)
        nn.init.normal_(self.init_proj.weight, std=0.02)
        nn.init.zeros_(self.init_proj.bias)

        self.adapters = nn.ModuleList([
            SSADPAdapter(
                main_dim=main_dim,
                aux_dim=aux_dim,
                bottleneck=bottleneck,
                is_last=(k == depth - 1),
            )
            for k in range(depth)
        ])

    def forward(self, hidden_states: Sequence[torch.Tensor]) -> torch.Tensor:
        """
        hidden_states: list/tuple length (num_layers+1), each (B, T, main_dim).
        Returns scalar ADP loss for this segment.
        """
        y_aux = self.init_proj(hidden_states[self.start])

        total_loss = torch.zeros(1, device=hidden_states[0].device,
                                 dtype=hidden_states[0].dtype)
        for k, adapter in enumerate(self.adapters):
            l = self.start + k
            y_l    = hidden_states[l]
            y_next = hidden_states[l + 1]
            _, y_aux_next, step_loss = adapter(y_l, y_aux, y_next)
            total_loss = total_loss + step_loss
            if y_aux_next is not None:
                y_aux = y_aux_next

        return (total_loss / self.depth * self.loss_weight).squeeze()
