
import os
import pandas as pd
import matplotlib.pyplot as plt

IN_CSV = "outputs/metrics_summary.csv"
OUT_DIR = "outputs/figures"

def save_barplot(df, metric, ylabel, out_png):
    modes = ["baseline", "hybrid"]
    ks = sorted(df["k"].unique())
    width = 0.35

    fig, ax = plt.subplots(figsize=(6, 4))
    x = range(len(ks))
    for i, mode in enumerate(modes):
        vals = [df[(df["mode"] == mode) & (df["k"] == k)][metric].values[0] for k in ks]
        offset = (i - 0.5) * width
        ax.bar([xi + offset for xi in x], vals, width=width, label=mode)

    ax.set_xticks(list(x))
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("K")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{metric.upper()} vs K (baseline vs hybrid)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(IN_CSV)
    save_barplot(df, "precision", "Precision@K", os.path.join(OUT_DIR, "precision_vs_k.png"))
    save_barplot(df, "recall", "Recall@K", os.path.join(OUT_DIR, "recall_vs_k.png"))
    save_barplot(df, "map", "MAP@K", os.path.join(OUT_DIR, "map_vs_k.png"))
    print("Saved figures to", OUT_DIR)

if __name__ == "__main__":
    main()
