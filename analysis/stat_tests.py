"""
Paired t-test + Cohen's d: SS-ADP-Net vs each baseline.
Usage: python analysis/stat_tests.py --results_dir results/main --tables_dir tables
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

DATASETS   = ["sst2", "ag_news", "imdb", "mnli"]
BASELINES  = ["frozen_probe", "ia3", "loreft", "deep_supervision", "houlsby"]
OUR_METHOD = "ss_adp"


def load_per_seed(results_dir: str) -> dict:
    data = defaultdict(list)
    for f in Path(results_dir).glob("*_result.json"):
        try:
            r = json.loads(f.read_text())
            data[(r.get("method"), r.get("dataset"))].append(
                r.get("final_val_acc", 0)
            )
        except Exception:
            pass
    return data


def cohens_d(a, b) -> float:
    a, b = np.array(a), np.array(b)
    pooled = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    return float((np.mean(a) - np.mean(b)) / (pooled + 1e-9))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", default="results/main")
    p.add_argument("--tables_dir",  default="tables")
    args = p.parse_args()

    data  = load_per_seed(args.results_dir)
    lines = ["Statistical Significance: SS-ADP-Net vs Baselines", "=" * 60, ""]

    for ds in DATASETS:
        ours = data.get((OUR_METHOD, ds), [])
        if not ours:
            continue
        lines.append(f"Dataset: {ds.upper()}")
        lines.append(f"  SS-ADP-Net: {np.mean(ours)*100:.2f} ± {np.std(ours)*100:.2f}")
        for bl in BASELINES:
            bl_v = data.get((bl, ds), [])
            if not bl_v:
                continue
            if len(ours) < 2 or len(bl_v) < 2:
                lines.append(f"  vs {bl}: insufficient seeds")
                continue
            t, pv = stats.ttest_rel(ours, bl_v)
            d     = cohens_d(ours, bl_v)
            sig   = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else "ns"))
            lines.append(
                f"  vs {bl:22s}: t={t:+.3f}, p={pv:.4f} {sig}, d={d:+.3f}, "
                f"Δacc={np.mean(ours)*100 - np.mean(bl_v)*100:+.2f}%"
            )
        lines.append("")

    output = "\n".join(lines)
    print(output)
    Path(args.tables_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.tables_dir) / "stat_tests.txt").write_text(output)
    print(f"Saved → {args.tables_dir}/stat_tests.txt")


if __name__ == "__main__":
    main()
