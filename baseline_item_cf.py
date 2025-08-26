import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

DATA = "data/processed/clean_reviews.csv"
K = 5        
TOP_N = 10   

def train_test_interactions(df, test_size=0.2, seed=42):
    
    df_train, df_test = train_test_split(df, test_size=test_size, random_state=seed, stratify=None)
    return df_train.copy(), df_test.copy()

def build_user_item(df):
   
    ui = df.pivot_table(index="user_id", columns="book_id", values="rating", aggfunc="mean").fillna(0.0)
    return ui

def predict_item_based(ui_train):
   
    item_sim = cosine_similarity(ui_train.T)  # items x items
    np.fill_diagonal(item_sim, 0.0)
    item_sim = pd.DataFrame(item_sim, index=ui_train.columns, columns=ui_train.columns)

 
    numer = ui_train.values.dot(item_sim.values)
    denom = np.abs(item_sim.values).sum(axis=1, keepdims=True).T  
    denom[denom == 0] = 1e-9
    R_hat = numer / denom
    R_hat = pd.DataFrame(R_hat, index=ui_train.index, columns=ui_train.columns)
    return R_hat, item_sim

def precision_recall_at_k(R_hat, ui_train, df_test, k=5):
  
    test_by_user = df_test.groupby("user_id")
    users = list(R_hat.index)
    precisions, recalls = [], []

    for u in users:
     
        seen_train = set(ui_train.columns[(ui_train.loc[u] > 0).values]) if u in ui_train.index else set()
        
        if u not in R_hat.index:
            continue
        scores = R_hat.loc[u].sort_values(ascending=False)
        candidates = [i for i in scores.index if i not in seen_train][:k]

      
        if u not in test_by_user.groups:
            continue
        df_u_test = test_by_user.get_group(u)
        relevant = set(df_u_test.loc[df_u_test["rating"] >= 4, "book_id"].astype(str).tolist())

        hits = len([i for i in candidates if i in relevant])
        precisions.append(hits / max(len(candidates), 1))
        recalls.append(hits / max(len(relevant), 1) if len(relevant) > 0 else 0.0)

    prec = np.mean(precisions) if precisions else 0.0
    rec = np.mean(recalls) if recalls else 0.0
    return prec, rec

def topn_for_user(R_hat, ui_train, user_id, top_n=10):
    seen = set(ui_train.columns[(ui_train.loc[user_id] > 0).values]) if user_id in ui_train.index else set()
    scores = R_hat.loc[user_id].sort_values(ascending=False)
    recs = [i for i in scores.index if i not in seen][:top_n]
    return recs

def main():
    df = pd.read_csv(DATA, dtype={"user_id":str, "book_id":str})
 
    df_train, df_test = train_test_interactions(df, test_size=0.2, seed=42)


    ui_train = build_user_item(df_train)
    R_hat, item_sim = predict_item_based(ui_train)

    
    prec, rec = precision_recall_at_k(R_hat, ui_train, df_test, k=K)
    print(f"\nItem-Item CF Evaluation (K={K})")
    print(f"Precision@{K}: {prec:.4f}")
    print(f"Recall@{K}:    {rec:.4f}")

    user_id = df_train["user_id"].value_counts().index[0]
    recs = topn_for_user(R_hat, ui_train, user_id, top_n=TOP_N)

    print(f"\nTop {TOP_N} recommendations for user {user_id}:")
    for b in recs:
        print(f"- book_id: {b}")

if __name__ == "__main__":
    main()
