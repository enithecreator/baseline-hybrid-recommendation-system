import os, gzip, json
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

RAW_PATH = "data/raw/goodreads_reviews_dedup.json.gz"
OUT_CSV  = "data/processed/sentiment_reviews_full.csv"
CHUNK_SIZE = 100_000       



USE_PARQUET = False      
OUT_PARQUET_DIR = "data/processed/sentiment_parquet" 



def process_chunk(records, analyzer, chunk_idx, write_header=False):
    """Process a list of dicts (one chunk), return number of rows written."""
    if not records:
        return 0

    df = pd.DataFrame(records)

    cols = [c for c in ["user_id", "book_id", "rating", "review_text"] if c in df.columns]
    df = df[cols].copy()

   
    if "rating" in df.columns:
        df = df[df["rating"].notna()]
    if "review_text" in df.columns:
        df["review_text"] = df["review_text"].astype(str).str.strip()
        df = df[df["review_text"] != ""]
    else:
       
        return 0

    
    if "user_id" in df.columns:
        df["user_id"] = df["user_id"].astype(str)
    if "book_id" in df.columns:
        df["book_id"] = df["book_id"].astype(str)

    
    def score(text):
        return analyzer.polarity_scores(text)["compound"]

    df["sentiment_score"] = df["review_text"].apply(score)

    
    if USE_PARQUET:
        os.makedirs(OUT_PARQUET_DIR, exist_ok=True)
        out_path = os.path.join(OUT_PARQUET_DIR, f"part_{chunk_idx:06d}.parquet")
        try:
            import pyarrow  
            df.to_parquet(out_path, index=False)
        except Exception as e:
            print(f"Failed writing parquet for section {chunk_idx}: {e}")
           
            header = write_header and not os.path.exists(OUT_CSV)
            df.to_csv(OUT_CSV, mode="a", index=False, header=header, encoding="utf-8")
    else:
        header = write_header and not os.path.exists(OUT_CSV)
        df.to_csv(OUT_CSV, mode="a", index=False, header=header, encoding="utf-8")

    return len(df)

def main():
    if not os.path.exists(RAW_PATH):
        raise FileNotFoundError(f"Raw file not found at {RAW_PATH}")

    analyzer = SentimentIntensityAnalyzer()

   
    starting_chunk = 0
    rows_already = 0
    if os.path.exists(OUT_CSV) and not USE_PARQUET:
        
        try:
           
            rows_already = sum(1 for _ in open(OUT_CSV, "r", encoding="utf-8")) - 1  
        except Exception:
            rows_already = 0
        print(f"Resuming append to {OUT_CSV} (existing rows ≈ {max(rows_already,0)})")

    chunk = []
    chunk_idx = 0
    written_total = max(rows_already, 0)


    with gzip.open(RAW_PATH, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
                chunk.append(obj)
                if len(chunk) >= CHUNK_SIZE:
                    wrote = process_chunk(chunk, analyzer, chunk_idx, write_header=True)
                    written_total += wrote
                    chunk_idx += 1
                    if chunk_idx % REPORT_EVERY == 0:
                        print(f"Sections processed: {chunk_idx} | Rows appended this run: {written_total - rows_already}")
                    chunk = []  
            except json.JSONDecodeError:
           
                continue

    if chunk:
        wrote = process_chunk(chunk, analyzer, chunk_idx, write_header=True)
        written_total += wrote
        chunk_idx += 1

    print(f"\nDone. Chunks processed this run: {chunk_idx}")
    if USE_PARQUET:
        print(f"Output written as many parquet parts under: {OUT_PARQUET_DIR}")
    else:
        print(f"Output CSV: {OUT_CSV}")
        print(f"Approx total rows now in CSV (including previous runs): ~{written_total}")

if __name__ == "__main__":
    main()
