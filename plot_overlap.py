
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

IN_CSV = "outputs/recs_compare_top10.csv"
OUT_DIR = "outputs/figures"

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(IN_CSV)


    fig1, ax1 = plt.subplots(figsize=(6,4))
    ax1.hist(df["overlap@k"], bins=np.arange(-0.5, 10.5+1, 1), edgecolor="black")
    ax1.set_xticks(range(0, 11))
    ax1.set_xlabel("Overlap@10")
    ax1.set_ylabel("Count of users")
    ax1.set_title("Distribution of Overlap between Baseline and Hybrid (Top-10)")
    fig1.tight_layout()
    fig1.savefig(os.path.join(OUT_DIR, "overlap_hist.png"), dpi=200)
    plt.close(fig1)


    fig2, ax2 = plt.subplots(figsize=(6,4))
    ax2.hist(df["jaccard@k"], bins=20, edgecolor="black")
    ax2.set_xlabel("Jaccard@10")
    ax2.set_ylabel("Count of users")
    ax2.set_title("Distribution of Jaccard Similarity (Top-10)")
    fig2.tight_layout()
    fig2.savefig(os.path.join(OUT_DIR, "jaccard_hist.png"), dpi=200)
    plt.close(fig2)


    summary = {
        "mean_overlap": float(df["overlap@k"].mean()),
        "median_overlap": float(df["overlap@k"].median()),
        "mean_jaccard": float(df["jaccard@k"].mean()),
        "median_jaccard": float(df["jaccard@k"].median()),
        "users_compared": int(len(df)),
    }
    pd.DataFrame([summary]).to_csv("outputs/overlap_summary.csv", index=False)
    print("Saved overlap/Jaccard figures and outputs/overlap_summary.csv")

if __name__ == "__main__":
    main()
