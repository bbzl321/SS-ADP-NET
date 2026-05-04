"""
Ablation study runner. Sweeps one config axis at a time on a single dataset.

Usage:
  python experiments/run_ablation.py --axis segment_position --dataset sst2
  python experiments/run_ablation.py --axis segment_depth     --dataset sst2
  python experiments/run_ablation.py --axis aux_dim           --dataset sst2
  python experiments/run_ablation.py --axis loss_lambda       --dataset sst2
  python experiments/run_ablation.py --axis num_segments      --dataset sst2
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.cached_dataset import CachedFeatureDataset, make_collate_fn
from src.model.ss_adp_wrapper import SSADPClassifier
from src.training.trainer import SSADPTrainer
from src.utils.config import load_config

DATASET_SPLITS = {
    "sst2":    ("train", "validation"),
    "ag_news": ("train", "validation"),
    "imdb":    ("train", "validation"),
    "mnli":    ("train", "validation_matched"),
}
NUM_CLASSES   = {"sst2": 2, "ag_news": 4, "imdb": 2, "mnli": 3}
DATASET_TO_CFG = {
    "sst2":    "configs/sst2_ss_adp.yaml",
    "ag_news": "configs/agnews_ss_adp.yaml",
    "imdb":    "configs/imdb_ss_adp.yaml",
    "mnli":    "configs/mnli_ss_adp.yaml",
}

# Segment starts are list-relative indices into extracted_layers [6,7,8,9,15,16,17,18,24,25,26,32]
# Backbone layer → list index: 6→0, 7→1, 8→2, 9→3, 15→4, 16→5, 17→6, 18→7, 24→8, 25→9, 26→10, 32→11
ABLATION_CONFIGS = {
    "segment_position": [
        {"name": "early_only",  "segments": [{"start": 0, "depth": 2, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0}]},
        {"name": "middle_only", "segments": [{"start": 4, "depth": 2, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0}]},
        {"name": "late_only",   "segments": [{"start": 8, "depth": 2, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0}]},
        {"name": "early_late",  "segments": [{"start": 0, "depth": 2, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0},
                                             {"start": 8, "depth": 2, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0}]},
        {"name": "all_three",   "segments": [{"start": 0, "depth": 2, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0},
                                             {"start": 4, "depth": 2, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0},
                                             {"start": 8, "depth": 1, "aux_dim": 64,  "bottleneck": 128, "loss_weight": 0.5}]},
    ],
    "segment_depth": [
        {"name": "depth1", "segments": [{"start": 0, "depth": 1, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0},
                                        {"start": 4, "depth": 1, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0},
                                        {"start": 8, "depth": 1, "aux_dim": 64,  "bottleneck": 128, "loss_weight": 0.5}]},
        {"name": "depth2", "segments": [{"start": 0, "depth": 2, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0},
                                        {"start": 4, "depth": 2, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0},
                                        {"start": 8, "depth": 1, "aux_dim": 64,  "bottleneck": 128, "loss_weight": 0.5}]},
        {"name": "depth3", "segments": [{"start": 0, "depth": 3, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0},
                                        {"start": 4, "depth": 3, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0},
                                        {"start": 8, "depth": 1, "aux_dim": 64,  "bottleneck": 128, "loss_weight": 0.5}]},
    ],
    "aux_dim": [
        {"name": "aux32",  "segments": [{"start": 0, "depth": 2, "aux_dim": 32,  "bottleneck": 64,  "loss_weight": 1.0},
                                        {"start": 4, "depth": 2, "aux_dim": 32,  "bottleneck": 64,  "loss_weight": 1.0},
                                        {"start": 8, "depth": 1, "aux_dim": 32,  "bottleneck": 64,  "loss_weight": 0.5}]},
        {"name": "aux64",  "segments": [{"start": 0, "depth": 2, "aux_dim": 64,  "bottleneck": 128, "loss_weight": 1.0},
                                        {"start": 4, "depth": 2, "aux_dim": 64,  "bottleneck": 128, "loss_weight": 1.0},
                                        {"start": 8, "depth": 1, "aux_dim": 64,  "bottleneck": 128, "loss_weight": 0.5}]},
        {"name": "aux128", "segments": [{"start": 0, "depth": 2, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0},
                                        {"start": 4, "depth": 2, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0},
                                        {"start": 8, "depth": 1, "aux_dim": 64,  "bottleneck": 128, "loss_weight": 0.5}]},
        {"name": "aux256", "segments": [{"start": 0, "depth": 2, "aux_dim": 256, "bottleneck": 512, "loss_weight": 1.0},
                                        {"start": 4, "depth": 2, "aux_dim": 256, "bottleneck": 512, "loss_weight": 1.0},
                                        {"start": 8, "depth": 1, "aux_dim": 128, "bottleneck": 256, "loss_weight": 0.5}]},
    ],
    "loss_lambda": [
        {"name": "lambda0",   "lambda_pred_max": 0.0},
        {"name": "lambda005", "lambda_pred_max": 0.05},
        {"name": "lambda01",  "lambda_pred_max": 0.1},
        {"name": "lambda03",  "lambda_pred_max": 0.3},
        {"name": "lambda10",  "lambda_pred_max": 1.0},
    ],
    "num_segments": [
        {"name": "seg1", "segments": [{"start": 4, "depth": 2, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0}]},
        {"name": "seg2", "segments": [{"start": 0, "depth": 2, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0},
                                      {"start": 4, "depth": 2, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0}]},
        {"name": "seg3", "segments": [{"start": 0, "depth": 2, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0},
                                      {"start": 4, "depth": 2, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0},
                                      {"start": 8, "depth": 1, "aux_dim": 64,  "bottleneck": 128, "loss_weight": 0.5}]},
    ],
}


def run_one(name, variant_cfg, base_cfg, dataset, seed, out_dir, axis):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    n_classes   = NUM_CLASSES[dataset]
    tr_s, val_s = DATASET_SPLITS[dataset]
    collate     = make_collate_fn()
    bs          = base_cfg["training"]["batch_size"]

    train_ds = CachedFeatureDataset(base_cfg["data"]["cache_dir"], dataset, tr_s)
    val_ds   = CachedFeatureDataset(base_cfg["data"]["cache_dir"], dataset, val_s)
    train_dl = DataLoader(train_ds, batch_size=bs, shuffle=True,
                          num_workers=0, collate_fn=collate, pin_memory=False)
    val_dl   = DataLoader(val_ds,   batch_size=bs, shuffle=False,
                          num_workers=0, collate_fn=collate, pin_memory=False)

    segs  = variant_cfg.get("segments", base_cfg["ss_adp"]["segments"])
    lam   = variant_cfg.get("lambda_pred_max", base_cfg["ss_adp"]["lambda_pred_max"])
    model = SSADPClassifier(
        base_cfg["model"]["hidden_size"], base_cfg["model"]["num_layers"], n_classes, segs
    )
    run_nm = f"abl_{axis}_{name}_{dataset}_seed{seed}"

    trainer = SSADPTrainer(
        model=model, train_loader=train_dl, val_loader=val_dl, num_classes=n_classes,
        lr=base_cfg["training"]["lr"], weight_decay=base_cfg["training"]["weight_decay"],
        max_epochs=base_cfg["training"]["max_epochs"], patience=base_cfg["training"]["patience"],
        lambda_pred_max=lam, warmup_epochs=base_cfg["ss_adp"]["warmup_epochs"],
        device="cuda", save_dir=out_dir, run_name=run_nm,
    )
    result = trainer.train()
    result.update({"axis": axis, "variant": name, "dataset": dataset, "seed": seed})
    out = Path(out_dir) / f"{run_nm}_result.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--axis",     required=True, choices=list(ABLATION_CONFIGS.keys()))
    p.add_argument("--dataset",  default="sst2", choices=["sst2", "ag_news", "imdb", "mnli"])
    p.add_argument("--seed",     type=int, default=42)
    p.add_argument("--out_dir",  default="results/ablation")
    p.add_argument("--base_cfg", default="configs/base.yaml")
    args = p.parse_args()

    base_cfg = load_config(args.base_cfg, DATASET_TO_CFG[args.dataset])
    variants = ABLATION_CONFIGS[args.axis]
    for v in variants:
        name = v["name"]
        print(f"\n--- Ablation [{args.axis}] variant: {name} ---")
        r = run_one(name, v, base_cfg, args.dataset, args.seed, args.out_dir, args.axis)
        print(f"  val_acc = {r['final_val_acc']:.4f} | params = {r['trainable_params']:,}")


if __name__ == "__main__":
    main()
