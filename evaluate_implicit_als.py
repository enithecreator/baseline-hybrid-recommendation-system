
import os
import pickle
import numpy as np
from scipy import sparse
from tqdm import tqdm

MODELS_DIR = "models"
K = 10               
USER_SAMPLE = None    

def load_artifacts():
    def p(name): return os.path.join(MODELS_DIR, name)

    with open(p("als_hybrid.pkl"), "rb") as f:
        model = pickle.load(f)
    with open(p("user_map_hybrid.pkl"), "rb") as f:
        user_map = pickle.load(f)
    with open(p("item_map_hybrid.pkl"), "rb") as f:
        item_map = pickle.load(f)

    TR = sparse.load_npz(p("TR_hybrid.npz")).tocsr()
    TE = sparse.load_npz(p("TE_hybrid.npz")).tocsr()

    return model, user_map, item_map, TR, TE

def _unpack_recommend_output(res):
    """
    Handles implicit versions returning:
      - list of (item_id, score)
      - (ids_array, scores_array)
      - ids_array
    Returns list[item_id].
    """
    try:
        first = res[0]
        if isinstance(first, (list, tuple)) and len(first) >= 2:
            return [p[0] for p in res]
    except Exception:
        pass
    if isinstance(res, (list, tuple)) and len(res) == 2:
        ids, _ = res
        return list(np.asarray(ids).tolist())
    return list(np.asarray(res).tolist())

def precision_recall_map_at_k(model, TR, TE, k=10, user_sample=None, seed=42):
    n_users = TR.shape[0]
    users_with_test = np.where(TE.getnnz(axis=1) > 0)[0]

    if user_sample is not None and user_sample < len(users_with_test):
        rng = np.random.default_rng(seed)
        users_eval = rng.choice(users_with_test, size=user_sample, replace=False)
    else:
        users_eval = users_with_test

    precs, recs, maps = [], [], []

    for u in tqdm(users_eval, desc="Evaluating users"):
       
        if hasattr(model, "user_factors") and u >= model.user_factors.shape[0]:
            continue

        try:
            res = model.recommend(u, TR[u], N=k, filter_already_liked_items=True)
        except Exception:
          
            continue

        rec_items = _unpack_recommend_output(res)[:k]
        if not rec_items:
            continue

        test_items = set(TE[u].indices.tolist())
        if not test_items:
            continue

        hits = 0
        ap_sum = 0.0
        for rank, iid in enumerate(rec_items, start=1):
            if iid in test_items:
                hits += 1
                ap_sum += hits / rank

        prec = hits / k
        rec = hits / max(1, len(test_items))
        mapk = ap_sum / min(k, len(test_items))

        precs.append(prec)
        recs.append(rec)
        maps.append(mapk)

    mean = lambda arr: float(np.mean(arr)) if arr else 0.0
    return mean(precs), mean(recs), mean(maps), len(users_eval)

def main():
    model, user_map, item_map, TR, TE = load_artifacts()
    print(f"TR shape: {TR.shape} | TE shape: {TE.shape}")
    print(f"Train nnz: {TR.nnz:,} | Test nnz: {TE.nnz:,}")

    print("Evaluating hybrid model…")
    prec, rec, mapk, n_eval = precision_recall_map_at_k(
        model, TR, TE, k=K, user_sample=USER_SAMPLE
    )

    print(f"\nRESULTS  (mode=hybrid, K={K}, users_evaluated={n_eval})")
    print(f"Precision@{K}: {prec:.4f}")
    print(f"Recall@{K}:    {rec:.4f}")
    print(f"MAP@{K}:       {mapk:.4f}")

if __name__ == "__main__":
    main()
