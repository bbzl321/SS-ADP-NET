"""
Simplified IA³ baseline operating on cached hidden states.
Learns a per-dimension scaling vector applied to the final hidden representation.
#Params ≈ hidden_dim + num_classes*hidden_dim (~12K for hidden_dim=4096, 2 classes)
"""
import torch
import torch.nn as nn
from typing import Sequence, Optional, Tuple


class IA3Classifier(nn.Module):
    def __init__(self, main_dim: int, num_classes: int):
        super().__init__()
        self.scale      = nn.Parameter(torch.ones(main_dim))
        self.classifier = nn.Linear(main_dim, num_classes)
        nn.init.normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    def forward(
        self,
        hidden_states:  Sequence[torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        labels:         Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        final_h = hidden_states[-1].float()
        if attention_mask is not None:
            seq_len = attention_mask.sum(dim=1) - 1
            B = final_h.size(0)
            cls_vec = final_h[torch.arange(B, device=final_h.device), seq_len]
        else:
            cls_vec = final_h[:, -1, :]
        logits = self.classifier(cls_vec * self.scale)
        return logits, torch.zeros(1, device=logits.device, dtype=logits.dtype)

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
