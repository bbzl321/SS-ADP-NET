import torch
import torch.nn as nn
from typing import Sequence, Tuple, Optional


class FrozenLinearProbe(nn.Module):
    """Baseline: classify from last hidden state of frozen backbone. No adapters."""

    def __init__(self, main_dim: int, num_classes: int):
        super().__init__()
        self.classifier = nn.Linear(main_dim, num_classes)
        nn.init.normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    def forward(
        self,
        hidden_states:  Sequence[torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        labels:         Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        final_hidden = hidden_states[-1].float()  # (B, T, D)
        if attention_mask is not None:
            seq_len = attention_mask.sum(dim=1) - 1
            B = final_hidden.size(0)
            cls_vec = final_hidden[torch.arange(B, device=final_hidden.device), seq_len]
        else:
            cls_vec = final_hidden[:, -1, :]
        logits = self.classifier(cls_vec)
        adp_loss = torch.zeros(1, device=logits.device, dtype=logits.dtype)
        return logits, adp_loss

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
