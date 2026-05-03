import pytest
import torch
from model.ss_adp_adapter import SSADPAdapter


def test_adapter_output_shapes():
    B, T, d, aux, bot = 2, 10, 4096, 128, 256
    adapter = SSADPAdapter(main_dim=d, aux_dim=aux, bottleneck=bot, is_last=False)
    y_l    = torch.randn(B, T, d)
    y_aux  = torch.randn(B, T, aux)
    y_next = torch.randn(B, T, d)
    y_pred, y_aux_next, loss = adapter(y_l, y_aux, y_next)
    assert y_pred.shape    == (B, T, d),    f"pred shape {y_pred.shape}"
    assert y_aux_next.shape == (B, T, aux), f"aux shape {y_aux_next.shape}"
    assert loss.item() > 0


def test_adapter_last_step_no_aux():
    B, T, d, aux, bot = 2, 10, 4096, 128, 256
    adapter = SSADPAdapter(main_dim=d, aux_dim=aux, bottleneck=bot, is_last=True)
    y_l    = torch.randn(B, T, d)
    y_aux  = torch.randn(B, T, aux)
    y_next = torch.randn(B, T, d)
    y_pred, y_aux_next, loss = adapter(y_l, y_aux, y_next)
    assert y_aux_next is None
    assert y_pred.shape == (B, T, d)


def test_adapter_stop_gradient():
    """Target must be detached — gradients must not flow through y_next."""
    B, T, d, aux, bot = 1, 5, 128, 32, 64
    adapter = SSADPAdapter(main_dim=d, aux_dim=aux, bottleneck=bot, is_last=True)
    y_l    = torch.randn(B, T, d)
    y_aux  = torch.randn(B, T, aux)
    y_next = torch.randn(B, T, d, requires_grad=True)
    _, _, loss = adapter(y_l, y_aux, y_next)
    loss.backward()
    assert y_next.grad is None  # stop_gradient: no grad through target
