"""
Deep Supervision baseline: intermediate classifiers at layers [6, 16, 26].
Total loss = main_task_loss (from trainer) + aux_loss returned here.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Sequence, Tuple, Optional, List


class DeepSupervisionClassifier(nn.Module):
    def __init__(
        self,
        main_dim:    int,
        num_classes: int,
        aux_layers:  List[int] = None,
        aux_weight:  float     = 0.3,
    ):
        super().__init__()
        if aux_layers is None:
            aux_layers = [6, 16, 26]
        self.aux_layers = aux_layers
        self.aux_weight = aux_weight
        self.main_head  = nn.Linear(main_dim, num_classes)
        self.aux_heads  = nn.ModuleList([nn.Linear(main_dim, num_classes) for _ in aux_layers])
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)

    def _pool(self, h: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        h = h.float()
        if mask is not None:
            seq_len = mask.sum(dim=1) - 1
            return h[torch.arange(h.size(0), device=h.device), seq_len]
        return h[:, -1, :]

    def forward(
        self,
        hidden_states:  Sequence[torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        labels:         Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.main_head(self._pool(hidden_states[-1], attention_mask))
        aux_loss = torch.zeros(1, device=logits.device, dtype=logits.dtype)
        if labels is not None:
            for l_idx, head in zip(self.aux_layers, self.aux_heads):
                aux_logits = head(self._pool(hidden_states[l_idx], attention_mask))
                aux_loss = aux_loss + F.cross_entropy(aux_logits, labels)
            aux_loss = aux_loss / len(self.aux_layers)
        return logits, aux_loss * self.aux_weight

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
