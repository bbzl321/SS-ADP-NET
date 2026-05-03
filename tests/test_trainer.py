import torch
from torch.utils.data import Dataset, DataLoader
from model.ss_adp_wrapper import SSADPClassifier
from training.trainer import SSADPTrainer

SEG = [{"start": 1, "depth": 1, "aux_dim": 16, "bottleneck": 32, "loss_weight": 1.0}]

class MockDS(Dataset):
    def __init__(self, n=64, T=8, d=128, n_layers=4, n_cls=2):
        self.hidden = [torch.randn(n, T, d) for _ in range(n_layers + 1)]
        self.mask   = torch.ones(n, T, dtype=torch.long)
        self.labels = torch.randint(0, n_cls, (n,))
    def __len__(self): return len(self.labels)
    def __getitem__(self, i):
        return {"hidden_states":  [h[i] for h in self.hidden],
                "attention_mask": self.mask[i],
                "labels":         self.labels[i]}

def collate(batch):
    n_h = len(batch[0]["hidden_states"])
    return {
        "hidden_states":  [torch.stack([b["hidden_states"][l] for b in batch])
                           for l in range(n_h)],
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "labels":         torch.stack([b["labels"] for b in batch]),
    }

def test_trainer_one_epoch():
    model = SSADPClassifier(main_dim=128, num_layers=4, num_classes=2,
                            segment_configs=SEG)
    dl = DataLoader(MockDS(), batch_size=16, collate_fn=collate)
    trainer = SSADPTrainer(model, dl, dl, num_classes=2, max_epochs=1,
                           device="cpu", save_dir="/tmp/test_ss_adp_t6",
                           run_name="smoke")
    result = trainer.train()
    assert "best_val_acc" in result
    assert 0.0 <= result["best_val_acc"] <= 1.0
    assert result["trainable_params"] > 0
