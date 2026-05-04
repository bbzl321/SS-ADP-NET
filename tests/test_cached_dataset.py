import json
import tempfile
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from data.cached_dataset import CachedFeatureDataset, make_collate_fn


def _make_fake_cache(tmp_dir, N=20, T=16, hidden_size=64, num_layers=4):
    """Create a fake cache using .npy format (matches feature_extractor output)."""
    base = Path(tmp_dir) / "sst2" / "train"
    base.mkdir(parents=True)
    extracted_layers = list(range(num_layers + 1))
    for l in extracted_layers:
        arr = np.random.randn(N, T, hidden_size).astype(np.float16)
        np.save(str(base / f"hidden_layer_{l:02d}.npy"), arr)
    np.save(str(base / "attention_mask.npy"), np.ones((N, T), dtype=np.int32))
    np.save(str(base / "labels.npy"), np.random.randint(0, 2, size=(N,), dtype=np.int64))
    meta = {
        "dataset": "sst2", "split": "train", "N": N, "T": T,
        "num_layers": num_layers, "extracted_layers": extracted_layers,
    }
    (base / "meta.json").write_text(json.dumps(meta))
    return str(Path(tmp_dir))


def test_cached_dataset_len():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        cache_dir = _make_fake_cache(tmp)
        ds = CachedFeatureDataset(cache_dir, "sst2", "train")
        assert len(ds) == 20


def test_cached_dataset_item_structure():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        cache_dir = _make_fake_cache(tmp, N=10, T=16, hidden_size=64, num_layers=4)
        ds = CachedFeatureDataset(cache_dir, "sst2", "train")
        item = ds[0]
        assert "hidden_states" in item
        assert "attention_mask" in item
        assert "labels" in item
        assert len(item["hidden_states"]) == 5  # num_layers + 1
        assert item["hidden_states"][0].shape == (16, 64)  # (T, hidden_size)
        assert item["attention_mask"].shape == (16,)


def test_cached_dataset_layer_indices():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        cache_dir = _make_fake_cache(tmp, num_layers=4)
        ds = CachedFeatureDataset(cache_dir, "sst2", "train", layer_indices=[0, 2, 4])
        item = ds[0]
        assert len(item["hidden_states"]) == 3


def test_collate_fn_batching():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        cache_dir = _make_fake_cache(tmp, N=10, T=16, hidden_size=64, num_layers=4)
        ds = CachedFeatureDataset(cache_dir, "sst2", "train")
        dl = DataLoader(ds, batch_size=4, collate_fn=make_collate_fn())
        batch = next(iter(dl))
        assert len(batch["hidden_states"]) == 5
        assert batch["hidden_states"][0].shape == (4, 16, 64)  # (B, T, hidden_size)
        assert batch["attention_mask"].shape == (4, 16)
        assert batch["labels"].shape == (4,)
