"""
Generates all paper figures:
  1. Architecture diagram (no data needed)
  2. Main results bar chart
  3. Parameter-accuracy scatter
  4. Ablation line charts

Usage: python analysis/plot_results.py --tables_dir tables --out_dir figures
"""
import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns

matplotlib.rcParams.update({
    "font.family":     "DejaVu Serif",
    "font.size":       11,
    "axes.titlesize":  12,
    "axes.labelsize":  11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi":      300,
    "savefig.dpi":     300,
    "savefig.bbox":    "tight",
})

PALETTE = {
    "Frozen Probe":      "#6c757d",
    "IA³":               "#9b59b6",
    "LoReFT (rank=4)":   "#20c997",
    "Deep Supervision":  "#adb5bd",
    "Houlsby Adapter":   "#74c0fc",
    "SS-ADP-Net (Ours)": "#e63946",
}
DATASET_ORDER = ["SST-2", "AG News", "IMDB", "MNLI"]
METHOD_ORDER  = [
    "Frozen Probe", "IA³", "LoReFT (rank=4)",
    "Deep Supervision", "Houlsby Adapter", "SS-ADP-Net (Ours)",
]


def plot_architecture(out_path: str):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    def box(x, y, w, h, color, label, fontsize=9):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.1",
            facecolor=color, edgecolor="#333", linewidth=1.2
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
                fontsize=fontsize,
                fontweight="bold" if "ADP" in label or "Head" in label else "normal")

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#555", lw=1.2))

    boxes_x = [0.2, 1.6, 3.0, 4.4, 5.8, 7.2, 8.6]
    labels  = ["Embed", "Layer 6", "Layer 7", "...", "Layer 15", "...", "Layer 24"]
    colors  = ["#dee2e6", "#a9d6a9", "#a9d6a9", "#f8f9fa", "#74c0fc", "#f8f9fa", "#ffb347"]
    for i, (bx, lb, col) in enumerate(zip(boxes_x, labels, colors)):
        box(bx, 2.8, 1.2, 0.8, col, lb)
        if i < len(boxes_x) - 1:
            arrow(bx + 1.2, 3.2, boxes_x[i + 1], 3.2)

    box(1.6, 1.2, 2.8, 1.0, "#c3f3c3", "ADP Seg 1  (start=6, d=2)",  fontsize=8)
    arrow(2.2, 2.8, 2.2, 2.2)
    arrow(3.6, 2.2, 3.6, 2.8)
    box(5.8, 1.2, 1.4, 1.0, "#b3d7f5", "ADP Seg 2  (start=15, d=2)", fontsize=8)
    arrow(6.4, 2.8, 6.4, 2.2)
    box(8.6, 1.2, 1.2, 1.0, "#ffe0b2", "ADP Seg 3  (start=24, d=1)", fontsize=8)
    arrow(9.2, 2.8, 9.2, 2.2)
    box(8.6, 4.2, 1.2, 0.7, "#ffd700", "Cls Head", fontsize=9)
    arrow(9.2, 3.6, 9.2, 4.2)

    ax.text(0.5, 5.5, "SS-ADP-Net Architecture", fontsize=14, fontweight="bold", ha="left")
    ax.text(
        0.2, 0.4,
        "Green=Frozen LLaMA-3-8B layers  |  Colored=ADP modules (trainable)  |  "
        "Arrows=data flow + L_pred supervision",
        fontsize=8, color="#555"
    )
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved architecture → {out_path}")


def plot_main_bar(df: pd.DataFrame, out_path: str):
    methods = [m for m in METHOD_ORDER if m in df["Method"].values]
    n_ds    = len(DATASET_ORDER)
    x       = np.arange(n_ds)
    width   = 0.13

    fig, ax = plt.subplots(figsize=(11, 4.5))
    for i, method in enumerate(methods):
        row  = df[df["Method"] == method]
        if row.empty:
            continue
        vals, errs = [], []
        for ds in DATASET_ORDER:
            cell = str(row.iloc[0].get(ds, "0 ± 0"))
            if "±" in cell:
                m, s = cell.split("±")
                vals.append(float(m.strip()))
                errs.append(float(s.strip()))
            else:
                vals.append(0.0)
                errs.append(0.0)
        bars = ax.bar(x + i * width, vals, width,
                      label=method, color=PALETTE.get(method, "#999"),
                      alpha=0.88, yerr=errs, capsize=3,
                      error_kw={"linewidth": 1.2})
        if "Ours" in method:
            for bar in bars:
                bar.set_edgecolor("#c1121f")
                bar.set_linewidth(1.5)

    ax.set_xticks(x + width * (len(methods) - 1) / 2)
    ax.set_xticklabels(DATASET_ORDER)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Performance Comparison on Four NLP Benchmarks")
    ax.legend(loc="lower right", framealpha=0.9, ncol=2)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved main bar → {out_path}")


def plot_param_accuracy(df: pd.DataFrame, out_path: str):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for _, row in df.iterrows():
        method = row["Method"]
        try:
            acc = float(str(row.get("Avg", "0")).replace("—", "0"))
        except Exception:
            acc = 0.0
        params_str = str(row.get("#Params", "0")).replace(",", "")
        try:
            params = int(params_str) / 1e6
        except Exception:
            params = 0.0
        color  = PALETTE.get(method, "#333")
        marker = "*" if "Ours" in method else "o"
        size   = 220 if "Ours" in method else 80
        ax.scatter(params, acc, color=color, s=size, marker=marker, zorder=5, label=method)
        ax.annotate(method.replace(" (Ours)", ""), (params, acc),
                    textcoords="offset points", xytext=(6, 4), fontsize=9)
    ax.set_xlabel("Trainable Parameters (M)")
    ax.set_ylabel("Average Accuracy (%)")
    ax.set_title("Parameter Efficiency Comparison")
    ax.grid(linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved param-accuracy → {out_path}")


def plot_ablation_line(csv_path: str, axis_name: str, out_path: str):
    df       = pd.read_csv(csv_path)
    variants = df["Variant"].tolist()
    accs     = [float(str(a).replace("%", "")) for a in df["Val Acc (%)"].tolist()]
    fig, ax  = plt.subplots(figsize=(6, 4))
    ax.plot(variants, accs, marker="o", color="#e63946", linewidth=2, markersize=7)
    for x, y in zip(variants, accs):
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points",
                    xytext=(0, 8), fontsize=9, ha="center")
    ax.set_xlabel(axis_name.replace("_", " ").title())
    ax.set_ylabel("Validation Accuracy (%)")
    ax.set_title(f"Ablation: {axis_name.replace('_', ' ').title()} (SST-2)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved ablation {axis_name} → {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables_dir",  default="tables")
    parser.add_argument("--out_dir",     default="figures")
    args = parser.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    plot_architecture(f"{args.out_dir}/fig1_architecture.pdf")

    main_csv = Path(args.tables_dir) / "main_results.csv"
    if main_csv.exists():
        df = pd.read_csv(str(main_csv))
        plot_main_bar(df, f"{args.out_dir}/fig2_main_bar.pdf")
        plot_param_accuracy(df, f"{args.out_dir}/fig3_param_accuracy.pdf")

    for axis in ["segment_position", "segment_depth", "aux_dim", "loss_lambda", "num_segments"]:
        csv = Path(args.tables_dir) / f"ablation_{axis}.csv"
        if csv.exists():
            plot_ablation_line(str(csv), axis, f"{args.out_dir}/fig_abl_{axis}.pdf")


if __name__ == "__main__":
    main()
