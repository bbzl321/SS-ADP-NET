import torch


def warmup_lambda(epoch: int, max_val: float, warmup_epochs: int) -> float:
    """Linear warmup: 0 → max_val over warmup_epochs."""
    if warmup_epochs <= 0:
        return max_val
    return max_val * min(1.0, epoch / warmup_epochs)


def total_loss(
    task_loss: torch.Tensor,
    adp_loss:  torch.Tensor,
    lambda_p:  float,
) -> torch.Tensor:
    return task_loss + lambda_p * adp_loss
