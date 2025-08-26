import gzip, json, csv, os

SRC = "data/raw/goodreads_books.json.gz"  
DST = "data/processed/book_metadata.csv"
os.makedirs(os.path.dirname(DST), exist_ok=True)

def norm_author(auth):
 
    if isinstance(auth, list):
        names = []
        for a in auth:
            if isinstance(a, dict):
                nm = (a.get("name") or "").strip()
                if nm:
                    names.append(nm)
            elif isinstance(a, str):
                if a.strip():
                    names.append(a.strip())
        return ", ".join(names)
    if isinstance(auth, dict):
        return (auth.get("name") or "").strip()
    if isinstance(auth, str):
        return auth.strip()
    return ""

rows = 0
kept = 0
seen = set()

with gzip.open(SRC, "rt", encoding="utf-8") as f, open(DST, "w", newline="", encoding="utf-8") as out:
    w = csv.writer(out)
    w.writerow(["book_id", "title", "author"])
    for line in f:
        rows += 1
        try:
            obj = json.loads(line)
        except Exception:
            continue
        bid = str(obj.get("book_id", "")).strip()
        if not bid or bid in seen:
            continue
        title = (obj.get("title") or "").strip()
        author = norm_author(obj.get("authors"))
        
        if not title and not author:
            continue
        w.writerow([bid, title, author])
        kept += 1
        seen.add(bid)

print(f"Read lines: {rows:,}")
print(f"Wrote rows: {kept:,} to {DST}")
