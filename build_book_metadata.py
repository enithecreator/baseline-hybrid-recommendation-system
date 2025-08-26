import gzip
import json
import csv
from tqdm import tqdm
import os


INPUT_PATH = "data/raw/goodreads_reviews_dedup.json.gz"
OUTPUT_PATH = "data/processed/book_metadata.csv"


print("Counting total lines in dataset...")
with gzip.open(INPUT_PATH, "rt", encoding="utf-8") as f:
    total_lines = sum(1 for _ in f)

print(f"Total lines: {total_lines:,}")


with gzip.open(INPUT_PATH, "rt", encoding="utf-8") as f, \
     open(OUTPUT_PATH, "w", encoding="utf-8", newline="") as out_f:

    writer = csv.writer(out_f)
    writer.writerow(["book_id", "title", "author"])  

    for line in tqdm(f, total=total_lines, desc="Processing books"):
        try:
            book = json.loads(line)
            book_id = book.get("book_id")
            title = book.get("title", "").strip()
            authors = book.get("authors", [])
            if isinstance(authors, list):
                author = authors[0].get("name", "") if authors else ""
            else:
                author = str(authors)

            writer.writerow([book_id, title, author])

        except Exception as e:
            continue  

print(f"Done. Metadata saved to {OUTPUT_PATH}")
print(f"File size: {os.path.getsize(OUTPUT_PATH) / 1024:.1f} KB")
