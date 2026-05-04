import torch
from model.ss_adp_segment import SSADPSegment


def test_segment_depth2_shapes():
    B, T, d = 2, 10, 4096
    seg = SSADPSegment(start=0, depth=2, main_dim=d, aux_dim=128, bottleneck=256)
    # 12-element list matching the extracted_layers cache format
    hidden = [torch.randn(B, T, d) for _ in range(12)]
    loss = seg(hidden)
    assert isinstance(loss, torch.Tensor)
    assert loss.shape == ()   # scalar
    assert loss.item() >= 0


def test_segment_depth1_shapes():
    B, T, d = 2, 10, 4096
    seg = SSADPSegment(start=8, depth=1, main_dim=d, aux_dim=64, bottleneck=128)
    hidden = [torch.randn(B, T, d) for _ in range(12)]
    loss = seg(hidden)
    assert loss.item() >= 0


def test_segment_loss_differentiable():
    B, T, d = 1, 5, 128
    seg = SSADPSegment(start=1, depth=2, main_dim=d, aux_dim=32, bottleneck=64)
    hidden = [torch.randn(B, T, d) for _ in range(5)]
    loss = seg(hidden)
    loss.backward()
    grads = [p.grad for p in seg.parameters() if p.requires_grad]
    assert all(g is not None for g in grads)
