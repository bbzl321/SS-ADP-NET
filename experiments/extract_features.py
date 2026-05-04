"""
python experiments/extract_features.py
Extracts LLaMA-3-8B hidden states for all 4 datasets × train/val splits.
Estimated time: 1-2 hours total (one-time only). Uses caching — safe to re-run.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.feature_extractor import load_backbone, extract_and_save

DATASETS = [
    ("sst2",    "train"),
    ("sst2",    "validation"),
    ("ag_news", "train"),
    ("ag_news", "validation"),
    ("imdb",    "train"),
    ("imdb",    "validation"),
    ("mnli",    "train"),
    ("mnli",    "validation_matched"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone",    default="D:/pythonProject/sci-paper/model/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--out_dir",     default="results/features")
    parser.add_argument("--max_seq_len", type=int, default=128)
    parser.add_argument("--batch_size",  type=int, default=8)
    parser.add_argument("--no_8bit",     action="store_true")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Limit samples per split for quick test (e.g. 200)")
    args = parser.parse_args()

    print(f"Loading backbone from {args.backbone}")
    model, tokenizer = load_backbone(args.backbone, load_in_8bit=not args.no_8bit)

    for dataset_name, split in DATASETS:
        print(f"\n{'='*60}")
        print(f"Extracting {dataset_name} / {split}")
        extract_and_save(
            dataset_name=dataset_name,
            split=split,
            out_dir=args.out_dir,
            model=model,
            tokenizer=tokenizer,
            max_seq_len=args.max_seq_len,
            batch_size=args.batch_size,
            max_samples=args.max_samples,
        )

    print("\nAll extractions complete.")


if __name__ == "__main__":
    main()
