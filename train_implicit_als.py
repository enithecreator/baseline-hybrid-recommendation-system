import os
import pandas as pd
import numpy as np
from scipy import sparse
from implicit.als import AlternatingLeastSquares
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import pickle


MODE = "hybrid"   
ALPHA = 0.5      
SCALE = 40.0     
FACTORS = 64
REGULARIZATION = 0.01
ITERATIONS = 15
NUM_THREADS = 7
MODELS_DIR = "models"
DATA_PATH = "data/processed/sentiment_reviews_subset.csv"


os.makedirs(MODELS_DIR, exist_ok=True)

def main():
    print(f"Loading data from {DATA_PATH} …")
    df = pd.read_csv(DATA_PATH)

    
    df = df[pd.to_numeric(df["rating"], errors="coerce").notnull()]
    print(f"Dropped {len(df) - len(df)} rows with non-numeric rating")
    print(f"Data loaded: {len(df):,} rows")

    
    if MODE == "baseline":
        df["weight"] = df["rating"].clip(1, 5)
    elif MODE == "hybrid":
        if "sentiment_score" not in df.columns:
            raise ValueError("Hybrid mode requires 'sentiment_score' column")
        r_norm = (df["rating"].clip(1, 5) - 1.0) / 4.0 
        s_factor = 1.0 + ALPHA * df["sentiment_score"].clip(-1, 1)
        df["weight"] = (r_norm * s_factor).clip(0.0, 1.5)
    else:
        raise ValueError("MODE must be 'baseline' or 'hybrid'")
    df["weight"] = (SCALE * df["weight"]).astype("float32")

    
    user_ids = {u: i for i, u in enumerate(df["user_id"].unique())}
    item_ids = {b: i for i, b in enumerate(df["book_id"].unique())}

    df["user_idx"] = df["user_id"].map(user_ids)
    df["item_idx"] = df["book_id"].map(item_ids)

    num_users = len(user_ids)
    num_items = len(item_ids)
    print(f"Unique users: {num_users:,} | Unique items: {num_items:,}")

    
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    TR = sparse.coo_matrix(
        (train_df["weight"], (train_df["user_idx"], train_df["item_idx"])),
        shape=(num_users, num_items)
    ).tocsr()

    TE = sparse.coo_matrix(
        (test_df["weight"], (test_df["user_idx"], test_df["item_idx"])),
        shape=(num_users, num_items)
    ).tocsr()

    print(f"TR shape: {TR.shape} | TE shape: {TE.shape}")
    print(f"Train nnz: {TR.nnz:,} | Test nnz: {TE.nnz:,}")

    
    print(f"Training ALS model ({MODE}) with {NUM_THREADS} threads …")
    model = AlternatingLeastSquares(
        factors=FACTORS,
        regularization=REGULARIZATION,
        iterations=ITERATIONS,
        num_threads=NUM_THREADS
    )
    model.fit(TR)

    
    print("Saving model and artifacts …")
    with open(os.path.join(MODELS_DIR, f"als_{MODE}.pkl"), "wb") as f:
        pickle.dump(model, f)

    with open(os.path.join(MODELS_DIR, f"user_map_{MODE}.pkl"), "wb") as f:
        pickle.dump(user_ids, f)

    with open(os.path.join(MODELS_DIR, f"item_map_{MODE}.pkl"), "wb") as f:
        pickle.dump(item_ids, f)

    sparse.save_npz(os.path.join(MODELS_DIR, f"TR_{MODE}.npz"), TR)
    sparse.save_npz(os.path.join(MODELS_DIR, f"TE_{MODE}.npz"), TE)

    print(f"Done. Artifacts saved in '{MODELS_DIR}' for MODE='{MODE}'")

if __name__ == "__main__":
    main()
