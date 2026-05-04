"""
Simplified LoReFT baseline (Wu et al., NeurIPS 2024).
Applies low-rank linear subspace intervention to the final hidden state:
  h' = h + R^T(W*h + b)   where R ∈ R^{rank×d} (orthonormal subspace).
#Params = rank*d (R) + rank*d (W) + rank (b) + d*num_classes + num_classes
"""
import torch
import torch.nn as nn
from typing import Sequence, Optional, Tuple


class LoReFTClassifier(nn.Module):
    def __init__(self, main_dim: int, num_classes: int, rank: int = 4):
        super().__init__()
        self.rank = rank
        self.R = nn.Parameter(torch.empty(rank, main_dim))
        self.W = nn.Parameter(torch.empty(rank, main_dim))
        self.b = nn.Parameter(torch.zeros(rank))
        self.classifier = nn.Linear(main_dim, num_classes)
        nn.init.orthogonal_(self.R)
        nn.init.normal_(self.W, std=0.02)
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
            h = final_h[torch.arange(B, device=final_h.device), seq_len]
        else:
            h = final_h[:, -1, :]
        edit   = h @ self.W.T + self.b   # (B, rank)
        h_prime = h + edit @ self.R      # (B, d)
        logits = self.classifier(h_prime)
        return logits, torch.zeros(1, device=logits.device, dtype=logits.dtype)

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
