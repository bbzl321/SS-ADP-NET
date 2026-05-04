import json
from pathlib import Path
from typing import List, Optional
import numpy as np
import torch
from torch.utils.data import Dataset


class CachedFeatureDataset(Dataset):
    """
    Reads pre-extracted LLaMA hidden states from disk.
    Supports .npy memmap format (primary) and legacy .pt format.
    Returns items with float32 hidden states.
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
        extracted = meta.get("extracted_layers", list(range(meta["num_layers"] + 1)))

        if layer_indices is None:
            layer_indices = extracted
        missing = set(layer_indices) - set(extracted)
        if missing:
            raise ValueError(f"Layers {sorted(missing)} not in cache extracted_layers {extracted}")
        self.layer_indices = layer_indices

        # Load hidden states — .npy (memmap-friendly) preferred, fallback to .pt
        self.hidden_states: List = []
        for l in layer_indices:
            npy_path = base / f"hidden_layer_{l:02d}.npy"
            pt_path  = base / f"hidden_layer_{l:02d}.pt"
            if npy_path.exists():
                self.hidden_states.append(np.load(str(npy_path), mmap_mode="r"))
            else:
                t = torch.load(pt_path, map_location="cpu", weights_only=True)
                self.hidden_states.append(t.numpy())

        mask_npy = base / "attention_mask.npy"
        lbl_npy  = base / "labels.npy"
        if mask_npy.exists():
            self._mask   = np.load(str(mask_npy))
            self._labels = np.load(str(lbl_npy))
        else:
            self._mask   = torch.load(base / "attention_mask.pt", map_location="cpu", weights_only=True).numpy()
            self._labels = torch.load(base / "labels.pt",         map_location="cpu", weights_only=True).numpy()

        self.N = meta["N"]

    def __len__(self) -> int:
        return self.N

    def __getitem__(self, idx: int) -> dict:
        return {
            "hidden_states": [
                torch.from_numpy(np.array(h[idx], dtype=np.float32))
                for h in self.hidden_states
            ],
            "attention_mask": torch.from_numpy(np.array(self._mask[idx], dtype=np.int64)),
            "labels":         torch.tensor(int(self._labels[idx]), dtype=torch.long),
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
