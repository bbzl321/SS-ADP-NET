"""
Train one method on one dataset for one seed and save results.

Usage:
  python experiments/run_main.py --method ss_adp --dataset sst2 --seed 42
  python experiments/run_main.py --method frozen_probe --dataset ag_news --seed 42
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
from src.utils.config import load_config
from src.training.trainer import SSADPTrainer

DATASET_SPLITS = {
    "sst2":    ("train", "validation"),
    "ag_news": ("train", "validation"),
    "imdb":    ("train", "validation"),
    "mnli":    ("train", "validation_matched"),
}
NUM_CLASSES = {"sst2": 2, "ag_news": 4, "imdb": 2, "mnli": 3}

DATASET_TO_CFG = {
    "sst2":    "configs/sst2_ss_adp.yaml",
    "ag_news": "configs/agnews_ss_adp.yaml",
    "imdb":    "configs/imdb_ss_adp.yaml",
    "mnli":    "configs/mnli_ss_adp.yaml",
}


def build_model(method: str, cfg: dict, num_classes: int):
    main_dim   = cfg["model"]["hidden_size"]
    num_layers = cfg["model"]["num_layers"]

    if method == "frozen_probe":
        from src.baselines.frozen_probe import FrozenLinearProbe
        return FrozenLinearProbe(main_dim, num_classes)
    elif method == "deep_supervision":
        from src.baselines.deep_supervision import DeepSupervisionClassifier
        # We load layer_indices=[0,5,10,11] → 4-element list [bl6, bl16, bl26, bl32]
        # aux_layers are positions in that 4-element list: [0,1,2]; main uses [-1]=bl32
        return DeepSupervisionClassifier(main_dim, num_classes, aux_layers=[0, 1, 2])
    elif method == "houlsby":
        from src.baselines.houlsby_adapter import HoulsbyAdapterClassifier
        return HoulsbyAdapterClassifier(main_dim, num_classes, bottleneck=64)
    elif method == "ia3":
        from src.baselines.ia3_baseline import IA3Classifier
        return IA3Classifier(main_dim, num_classes)
    elif method == "loreft":
        from src.baselines.loreft_baseline import LoReFTClassifier
        rank = cfg.get("ss_adp", {}).get("loreft_rank", 4)
        return LoReFTClassifier(main_dim, num_classes, rank=rank)
    elif method == "ss_adp":
        from src.model.ss_adp_wrapper import SSADPClassifier
        return SSADPClassifier(main_dim, num_layers, num_classes, cfg["ss_adp"]["segments"])
    else:
        raise ValueError(f"Unknown method: {method}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method",   required=True,
                        choices=["frozen_probe", "deep_supervision", "houlsby", "ia3", "loreft", "ss_adp"])
    parser.add_argument("--dataset",  required=True,
                        choices=["sst2", "ag_news", "imdb", "mnli"])
    parser.add_argument("--seed",     type=int, default=42)
    parser.add_argument("--base_cfg", default="configs/base.yaml")
    parser.add_argument("--out_dir",  default="results/main")
    parser.add_argument("--device",   default="cuda")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    cfg = load_config(args.base_cfg, DATASET_TO_CFG[args.dataset])
    num_classes = NUM_CLASSES[args.dataset]
    tr_split, val_split = DATASET_SPLITS[args.dataset]

    # Only load the layers each method actually needs to avoid reading ~800 MB/batch.
    # Values are actual backbone layer numbers (must be in extracted_layers cache).
    # Loaded list positions: frozen_probe/ia3/loreft/houlsby get [bl32] → [-1]=bl32 ✓
    # deep_supervision gets [bl6, bl16, bl26, bl32] → aux_layers=[0,1,2], main=[-1] ✓
    # ss_adp needs all 12 in order (segment starts are list-relative positions).
    LAYER_INDICES = {
        "frozen_probe":     [32],
        "ia3":              [32],
        "loreft":           [32],
        "houlsby":          [32],
        "deep_supervision": [6, 16, 26, 32],
        "ss_adp":           None,
    }
    layer_indices = LAYER_INDICES.get(args.method)

    print(f"Loading cached features for {args.dataset} ...")
    train_ds = CachedFeatureDataset(cfg["data"]["cache_dir"], args.dataset, tr_split,
                                    layer_indices=layer_indices)
    val_ds   = CachedFeatureDataset(cfg["data"]["cache_dir"], args.dataset, val_split,
                                    layer_indices=layer_indices)

    collate  = make_collate_fn()
    bs       = cfg["training"]["batch_size"]
    train_dl = DataLoader(train_ds, batch_size=bs, shuffle=True,
                          num_workers=0, collate_fn=collate, pin_memory=False)
    val_dl   = DataLoader(val_ds,   batch_size=bs, shuffle=False,
                          num_workers=0, collate_fn=collate, pin_memory=False)

    model = build_model(args.method, cfg, num_classes)
    print(f"Method: {args.method} | Trainable params: {model.count_trainable_params():,}")

    run_name = f"{args.method}_{args.dataset}_seed{args.seed}"
    trainer  = SSADPTrainer(
        model=model,
        train_loader=train_dl,
        val_loader=val_dl,
        num_classes=num_classes,
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"]["weight_decay"],
        max_epochs=cfg["training"]["max_epochs"],
        patience=cfg["training"]["patience"],
        lambda_pred_max=cfg["ss_adp"]["lambda_pred_max"],
        warmup_epochs=cfg["ss_adp"]["warmup_epochs"],
        device=args.device,
        save_dir=args.out_dir,
        run_name=run_name,
    )

    result = trainer.train()
    result["method"]  = args.method
    result["dataset"] = args.dataset
    result["seed"]    = args.seed
    out = Path(args.out_dir) / f"{run_name}_result.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"Final val accuracy: {result['final_val_acc']:.4f}")


if __name__ == "__main__":
    main()
