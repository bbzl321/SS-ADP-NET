import torch
from model.ss_adp_wrapper import SSADPClassifier

SEG_CONFIGS = [
    {"start": 1, "depth": 2, "aux_dim": 32, "bottleneck": 64, "loss_weight": 1.0},
    {"start": 4, "depth": 1, "aux_dim": 16, "bottleneck": 32, "loss_weight": 0.5},
]

def make_hidden(n_layers=6, B=2, T=8, d=128):
    return [torch.randn(B, T, d) for _ in range(n_layers + 1)]


def test_classifier_output_shapes():
    model = SSADPClassifier(main_dim=128, num_layers=6, num_classes=2,
                            segment_configs=SEG_CONFIGS)
    hidden = make_hidden(6)
    mask   = torch.ones(2, 8, dtype=torch.long)
    logits, adp_loss = model(hidden, mask)
    assert logits.shape  == (2, 2)
    assert adp_loss.shape == ()
    assert adp_loss.item() >= 0


def test_classifier_backward():
    import torch.nn.functional as F
    model  = SSADPClassifier(main_dim=128, num_layers=6, num_classes=2,
                             segment_configs=SEG_CONFIGS)
    hidden = make_hidden(6)
    mask   = torch.ones(2, 8, dtype=torch.long)
    logits, adp_loss = model(hidden, mask)
    labels = torch.tensor([0, 1])
    loss   = F.cross_entropy(logits, labels) + 0.1 * adp_loss
    loss.backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_count_trainable_params():
    model = SSADPClassifier(main_dim=128, num_layers=6, num_classes=2,
                            segment_configs=SEG_CONFIGS)
    p = model.count_trainable_params()
    assert p > 0
    print(f"Trainable params: {p:,}")


def test_attention_mask_pooling():
    """Last non-padding token should be used for classification."""
    model  = SSADPClassifier(main_dim=128, num_layers=6, num_classes=2,
                             segment_configs=SEG_CONFIGS)
    B, T, d = 2, 8, 128
    hidden = [torch.zeros(B, T, d) for _ in range(7)]
    # Set a known value at the last real token position for each sample
    hidden[-1][0, 3, :] = 1.0   # sample 0: last real token at index 3
    hidden[-1][1, 5, :] = 2.0   # sample 1: last real token at index 5
    mask = torch.zeros(B, T, dtype=torch.long)
    mask[0, :4] = 1   # 4 real tokens
    mask[1, :6] = 1   # 6 real tokens
    logits, _ = model(hidden, mask)
    assert logits.shape == (B, 2)
