"""
Houlsby-style bottleneck adapter applied to cached hidden states.
For the LAST hidden layer: h -> down -> act -> up + residual.
Classifier uses the adapted final hidden state.
"""
import torch
import torch.nn as nn
from typing import Sequence, Tuple, Optional


class LayerAdapter(nn.Module):
    def __init__(self, dim: int, bottleneck: int):
        super().__init__()
        self.down = nn.Linear(dim, bottleneck)
        self.act  = nn.GELU()
        self.up   = nn.Linear(bottleneck, dim)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)   # zero init -> identity at start
        nn.init.zeros_(self.up.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.up(self.act(self.down(h)))


class HoulsbyAdapterClassifier(nn.Module):
    """
    Bottleneck adapter on the final cached hidden state, then classification.
    """

    def __init__(
        self,
        main_dim:    int,
        num_classes: int,
        bottleneck:  int = 64,
    ):
        super().__init__()
        self.adapter    = LayerAdapter(main_dim, bottleneck)
        self.classifier = nn.Linear(main_dim, num_classes)
        nn.init.normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    def forward(
        self,
        hidden_states:  Sequence[torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        labels:         Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        final_h = self.adapter(hidden_states[-1].float())
        if attention_mask is not None:
            seq_len = attention_mask.sum(dim=1) - 1
            B = final_h.size(0)
            cls_vec = final_h[torch.arange(B, device=final_h.device), seq_len]
        else:
            cls_vec = final_h[:, -1, :]
        logits = self.classifier(cls_vec)
        return logits, torch.zeros(1, device=logits.device, dtype=logits.dtype)

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
