"""
Parse JSON result files → aggregated CSV and LaTeX table.

Usage:
  python analysis/collect_results.py --results_dir results/main --out_dir tables
  python analysis/collect_results.py --results_dir results/ablation --out_dir tables --mode ablation
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

METHOD_DISPLAY = {
    "frozen_probe":     "Frozen Probe",
    "ia3":              "IA³",
    "loreft":           "LoReFT (rank=4)",
    "deep_supervision": "Deep Supervision",
    "houlsby":          "Houlsby Adapter",
    "ss_adp":           "SS-ADP-Net (Ours)",
}
DATASET_ORDER   = ["sst2", "ag_news", "imdb", "mnli"]
DATASET_DISPLAY = {"sst2": "SST-2", "ag_news": "AG News", "imdb": "IMDB", "mnli": "MNLI"}


def load_results(results_dir: str) -> list:
    rows = []
    for f in Path(results_dir).glob("*_result.json"):
        try:
            r = json.loads(f.read_text())
            rows.append(r)
        except Exception:
            pass
    return rows


def aggregate_main(rows: list) -> pd.DataFrame:
    data = defaultdict(list)
    params_map = {}
    for r in rows:
        key = (r.get("method"), r.get("dataset"))
        data[key].append(r.get("final_val_acc", r.get("best_val_acc", 0)))
        params_map[r.get("method")] = r.get("trainable_params", 0)

    records = []
    for method, display in METHOD_DISPLAY.items():
        row = {"Method": display}
        accs = []
        for ds in DATASET_ORDER:
            vals = data.get((method, ds), [])
            if vals:
                mean = np.mean(vals) * 100
                std  = np.std(vals)  * 100
                row[DATASET_DISPLAY[ds]] = f"{mean:.2f} ± {std:.2f}"
                accs.append(mean)
            else:
                row[DATASET_DISPLAY[ds]] = "—"
        row["Avg"]     = f"{np.mean(accs):.2f}" if accs else "—"
        row["#Params"] = f"{params_map.get(method, 0):,}"
        records.append(row)
    return pd.DataFrame(records)


def to_latex(df: pd.DataFrame) -> str:
    cols   = df.columns.tolist()
    header = " & ".join([f"\\textbf{{{c}}}" for c in cols]) + " \\\\"
    lines  = [
        "\\begin{table}[h]",
        "\\centering",
        "\\caption{Main results on four NLP benchmarks (accuracy \\%). Avg is macro-average.}",
        "\\label{tab:main_results}",
        f"\\begin{{tabular}}{{{'l' + 'c' * (len(cols) - 1)}}}",
        "\\toprule",
        header,
        "\\midrule",
    ]
    for _, row in df.iterrows():
        line = " & ".join(str(row[c]) for c in cols) + " \\\\"
        if "Ours" in row["Method"]:
            line = "\\rowcolor{gray!15} " + line
        lines.append(line)
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results/main")
    parser.add_argument("--out_dir",     default="tables")
    parser.add_argument("--mode",        default="main", choices=["main", "ablation"])
    args = parser.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    rows = load_results(args.results_dir)
    print(f"Loaded {len(rows)} result files from {args.results_dir}")

    if args.mode == "main":
        df = aggregate_main(rows)
        csv_path   = Path(args.out_dir) / "main_results.csv"
        latex_path = Path(args.out_dir) / "main_results.tex"
        df.to_csv(csv_path, index=False)
        latex_path.write_text(to_latex(df))
        print(df.to_string())
        print(f"\nSaved → {csv_path}, {latex_path}")
    else:
        by_axis = defaultdict(list)
        for r in rows:
            by_axis[r.get("axis", "unknown")].append(r)
        for axis, axis_rows in by_axis.items():
            records = [
                {
                    "Variant":     r.get("variant"),
                    "Val Acc (%)": f"{r.get('final_val_acc', 0) * 100:.2f}",
                    "#Params":     f"{r.get('trainable_params', 0):,}",
                }
                for r in sorted(axis_rows, key=lambda x: x.get("variant", ""))
            ]
            df = pd.DataFrame(records)
            df.to_csv(Path(args.out_dir) / f"ablation_{axis}.csv", index=False)
            print(f"\n=== Ablation: {axis} ===")
            print(df.to_string())


if __name__ == "__main__":
    main()
