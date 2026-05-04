"""
python experiments/extract_features.py
Extracts LLaMA-3-8B hidden states for all 4 datasets × train/val splits.
Estimated time: 1-2 hours total (one-time only). Uses caching — safe to re-run.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.feature_extractor import load_backbone, extract_and_save, DEFAULT_EXTRACT_LAYERS

# (dataset, split, is_train)
DATASETS = [
    ("sst2",    "train",             True),
    ("sst2",    "validation",        False),
    ("ag_news", "train",             True),
    ("ag_news", "validation",        False),
    ("imdb",    "train",             True),
    ("imdb",    "validation",        False),
    ("mnli",    "train",             True),
    ("mnli",    "validation_matched", False),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone",       default="D:/pythonProject/sci-paper/model/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--out_dir",        default="results/features")
    parser.add_argument("--max_seq_len",    type=int, default=128)
    parser.add_argument("--batch_size",     type=int, default=8)
    parser.add_argument("--no_8bit",        action="store_true")
    parser.add_argument("--train_samples",  type=int, default=5000,
                        help="Max samples for train splits (default 5000)")
    parser.add_argument("--val_samples",    type=int, default=1000,
                        help="Max samples for val splits (default 1000)")
    args = parser.parse_args()

    print(f"Loading backbone from {args.backbone}")
    model, tokenizer = load_backbone(args.backbone, load_in_8bit=not args.no_8bit)
    print(f"Extracting layers: {DEFAULT_EXTRACT_LAYERS}")
    print(f"Train samples: {args.train_samples} | Val samples: {args.val_samples}")

    for dataset_name, split, is_train in DATASETS:
        max_samples = args.train_samples if is_train else args.val_samples
        print(f"\n{'='*60}")
        print(f"Extracting {dataset_name} / {split}  (max_samples={max_samples})")
        extract_and_save(
            dataset_name=dataset_name,
            split=split,
            out_dir=args.out_dir,
            model=model,
            tokenizer=tokenizer,
            max_seq_len=args.max_seq_len,
            batch_size=args.batch_size,
            max_samples=max_samples,
            layer_indices=DEFAULT_EXTRACT_LAYERS,
        )

    print("\nAll extractions complete.")


if __name__ == "__main__":
    main()
