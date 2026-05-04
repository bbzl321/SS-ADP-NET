import torch
from baselines.frozen_probe import FrozenLinearProbe
from baselines.deep_supervision import DeepSupervisionClassifier
from baselines.houlsby_adapter import HoulsbyAdapterClassifier
from baselines.ia3_baseline import IA3Classifier


def _make_inputs(B=2, T=10, D=64, L=33):
    hidden = [torch.randn(B, T, D) for _ in range(L)]
    mask = torch.ones(B, T, dtype=torch.long)
    labels = torch.randint(0, 2, (B,))
    return hidden, mask, labels


def test_frozen_probe_shapes():
    hidden, mask, labels = _make_inputs()
    m = FrozenLinearProbe(64, 2)
    logits, loss = m(hidden, mask, labels)
    assert logits.shape == (2, 2)
    assert loss.item() == 0.0


def test_frozen_probe_no_mask():
    hidden, _, labels = _make_inputs()
    m = FrozenLinearProbe(64, 2)
    logits, _ = m(hidden, None, labels)
    assert logits.shape == (2, 2)


def test_frozen_probe_param_count():
    m = FrozenLinearProbe(64, 2)
    assert m.count_trainable_params() == 64 * 2 + 2  # weight + bias


def test_deep_supervision_shapes():
    hidden, mask, labels = _make_inputs(L=33)
    m = DeepSupervisionClassifier(64, 2, aux_layers=[6, 16, 26])
    logits, aux_loss = m(hidden, mask, labels)
    assert logits.shape == (2, 2)
    assert aux_loss.item() > 0  # aux_loss > 0 when labels provided


def test_deep_supervision_no_labels():
    hidden, mask, _ = _make_inputs(L=33)
    m = DeepSupervisionClassifier(64, 2)
    logits, aux_loss = m(hidden, mask, None)
    assert logits.shape == (2, 2)
    assert aux_loss.item() == 0.0  # no loss without labels


def test_deep_supervision_param_count():
    m = DeepSupervisionClassifier(64, 2, aux_layers=[6, 16, 26])
    n = m.count_trainable_params()
    # 4 heads (1 main + 3 aux) x (64*2 + 2) = 4 x 130 = 520
    assert n == 4 * (64 * 2 + 2)


def test_houlsby_shapes():
    hidden = [torch.randn(2, 10, 64) for _ in range(33)]
    mask = torch.ones(2, 10, dtype=torch.long)
    m = HoulsbyAdapterClassifier(64, 32, 2, bottleneck=8)
    logits, loss = m(hidden, mask)
    assert logits.shape == (2, 2)
    assert loss.item() == 0.0


def test_houlsby_param_count():
    m = HoulsbyAdapterClassifier(4096, 32, 2, bottleneck=64)
    n = m.count_trainable_params()
    # 32 adapters x (4096*64 + 64 + 64*4096 + 4096) + classifier (4096*2 + 2)
    # Each LayerAdapter: down (4096*64+64) + up (64*4096+4096) = 262144+64+262144+4096 = 528448
    # 32 x 528448 + (4096*2+2) = 16,910,336 + 8194 = 16,918,530
    assert n > 500_000  # rough check: much larger than frozen probe


def test_ia3_shapes():
    hidden = [torch.randn(2, 10, 64) for _ in range(33)]
    mask = torch.ones(2, 10, dtype=torch.long)
    m = IA3Classifier(64, 2)
    logits, loss = m(hidden, mask)
    assert logits.shape == (2, 2)
    assert loss.item() == 0.0

def test_ia3_param_count():
    m = IA3Classifier(4096, 2)
    # scale: 4096, classifier weight: 4096*2=8192, bias: 2 → total: 4096+8192+2=12290
    assert m.count_trainable_params() == 12290
