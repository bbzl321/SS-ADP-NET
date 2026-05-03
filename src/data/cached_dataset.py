import json
from pathlib import Path
from typing import List, Optional
import torch
from torch.utils.data import Dataset


class CachedFeatureDataset(Dataset):
    """
    Reads pre-extracted LLaMA hidden states from disk.
    Returns items as dicts with 'hidden_states' (list of tensors), 'attention_mask', 'labels'.
    """

    def __init__(
        self,
        cache_dir:    str,
        dataset_name: str,
        split:        str,
        layer_indices: Optional[List[int]] = None,
    ):
        base = Path(cache_dir) / dataset_name / split
        meta = json.loads((base / "meta.json").read_text())
        num_layers = meta["num_layers"]

        if layer_indices is None:
            layer_indices = list(range(num_layers + 1))

        self.hidden_states = [
            torch.load(base / f"hidden_layer_{l:02d}.pt", map_location="cpu", weights_only=True)
            for l in layer_indices
        ]
        self.attention_mask = torch.load(base / "attention_mask.pt", map_location="cpu", weights_only=True)
        self.labels         = torch.load(base / "labels.pt",         map_location="cpu", weights_only=True)
        self.layer_indices  = layer_indices
        self.N = meta["N"]

    def __len__(self) -> int:
        return self.N

    def __getitem__(self, idx: int) -> dict:
        return {
            "hidden_states":  [h[idx] for h in self.hidden_states],
            "attention_mask": self.attention_mask[idx],
            "labels":         self.labels[idx],
        }


def make_collate_fn():
    """Collate function for DataLoader that handles list-of-tensors hidden states."""
    def collate(batch):
        n_layers = len(batch[0]["hidden_states"])
        return {
            "hidden_states": [
                torch.stack([b["hidden_states"][l] for b in batch])
                for l in range(n_layers)
            ],
            "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
            "labels":         torch.stack([b["labels"] for b in batch]),
        }
    return collate
