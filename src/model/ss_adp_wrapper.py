import torch
import torch.nn as nn
from typing import List, Sequence, Tuple, Optional
from model.ss_adp_segment import SSADPSegment


class SSADPClassifier(nn.Module):
    """
    Operates on PRE-EXTRACTED hidden states from a frozen backbone.
    hidden_states: list of (num_layers+1) tensors, each (B, T, main_dim).
    Segments compute L_ADP. Classifier uses last non-padding token of final layer.
    """

    def __init__(
        self,
        main_dim:        int,
        num_layers:      int,
        num_classes:     int,
        segment_configs: List[dict],
    ):
        super().__init__()
        self.segments = nn.ModuleList([
            SSADPSegment(
                start=cfg["start"],
                depth=cfg["depth"],
                main_dim=main_dim,
                aux_dim=cfg["aux_dim"],
                bottleneck=cfg["bottleneck"],
                loss_weight=cfg.get("loss_weight", 1.0),
            )
            for cfg in segment_configs
        ])
        self.classifier = nn.Linear(main_dim, num_classes)
        nn.init.normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    def forward(
        self,
        hidden_states:  Sequence[torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        labels:         Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # ADP loss
        adp_loss = sum(seg(hidden_states) for seg in self.segments)
        adp_loss = adp_loss / max(len(self.segments), 1)

        # Pool: last non-padding token from final hidden layer
        final_h = hidden_states[-1]   # (B, T, D)
        if attention_mask is not None:
            seq_len = (attention_mask.sum(dim=1) - 1).clamp(min=0)
            B = final_h.size(0)
            cls_vec = final_h[torch.arange(B, device=final_h.device), seq_len]
        else:
            cls_vec = final_h[:, -1, :]

        logits = self.classifier(cls_vec)
        return logits, adp_loss

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
