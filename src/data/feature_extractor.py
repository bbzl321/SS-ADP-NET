"""
Run LLaMA-3-8B on a dataset split and save all 33 hidden state tensors to disk.
Uses numpy memmap to write incrementally — avoids OOM for large datasets.

Saved format:
  results/features/{dataset}/{split}/
    hidden_layer_{i:02d}.npy   -- (N, T, 4096) float16 for i in 0..32
    attention_mask.npy         -- (N, T) int32
    labels.npy                 -- (N,) int64
    meta.json                  -- {"dataset", "split", "N", "T", "num_layers"}
"""
import json
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from tqdm import tqdm

from data.dataset_loader import load_split


def load_backbone(backbone_path: str, load_in_8bit: bool = True):
    """Load tokenizer + frozen LLaMA model once; reuse across multiple splits."""
    tokenizer = AutoTokenizer.from_pretrained(backbone_path)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    quant_cfg = BitsAndBytesConfig(load_in_8bit=True) if load_in_8bit else None
    model = AutoModelForCausalLM.from_pretrained(
        backbone_path,
        quantization_config=quant_cfg,
        dtype=None if load_in_8bit else torch.float16,
        device_map="auto",
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model, tokenizer


def extract_and_save(
    dataset_name:  str,
    split:         str,
    out_dir:       str,
    model,
    tokenizer,
    max_seq_len:   int  = 128,
    batch_size:    int  = 8,
    device:        str  = "cuda",
    max_samples:   int  = None,
):
    out_path = Path(out_dir) / dataset_name / split
    if (out_path / "meta.json").exists():
        print(f"Cache exists at {out_path}, skipping.")
        return

    out_path.mkdir(parents=True, exist_ok=True)

    ds = load_split(dataset_name, split, max_samples=max_samples)
    texts  = list(ds["text"])
    labels = list(ds["label"])
    N = len(texts)

    print(f"Tokenizing {N} samples (max_len={max_seq_len})")
    enc = tokenizer(
        texts,
        max_length=max_seq_len,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    input_ids      = enc["input_ids"]
    attention_mask = enc["attention_mask"]

    num_layers  = model.config.num_hidden_layers   # 32
    hidden_size = model.config.hidden_size          # 4096
    T = max_seq_len

    # Open memmap files — written directly to disk batch by batch
    print("Allocating memmap files on disk...")
    mmap_hidden = []
    for l in range(num_layers + 1):
        fname = out_path / f"hidden_layer_{l:02d}.npy"
        mmap = np.lib.format.open_memmap(
            str(fname), mode="w+", dtype="float16", shape=(N, T, hidden_size)
        )
        mmap_hidden.append(mmap)

    print("Running inference in batches...")
    for start in tqdm(range(0, N, batch_size)):
        end  = min(start + batch_size, N)
        ids  = input_ids[start:end].to(device)
        mask = attention_mask[start:end].to(device)
        with torch.no_grad():
            out = model(ids, attention_mask=mask, output_hidden_states=True)
        for l, h in enumerate(out.hidden_states):
            mmap_hidden[l][start:end] = h.cpu().to(torch.float16).numpy()
        del out, ids, mask

    print("Flushing memmap files...")
    for mmap in mmap_hidden:
        mmap.flush()
        del mmap

    # Save attention_mask and labels as regular numpy arrays
    np.save(out_path / "attention_mask.npy", attention_mask.numpy().astype(np.int32))
    np.save(out_path / "labels.npy", np.array(labels, dtype=np.int64))
    meta = {"dataset": dataset_name, "split": split, "N": N, "T": T, "num_layers": num_layers}
    (out_path / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Done. Saved {N} samples × {num_layers+1} layers to {out_path}")
