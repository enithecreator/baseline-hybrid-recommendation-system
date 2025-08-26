import gzip
import json
import pandas as pd


file_path = 'data/raw/goodreads_reviews_dedup.json.gz'

reviews = []
with gzip.open(file_path, 'rt', encoding='utf-8') as f:
    for i, line in enumerate(f):
        if i == 100000:
            break
        reviews.append(json.loads(line))


df = pd.DataFrame(reviews)

print("Columns:", df.columns.tolist())
print(df[['user_id', 'book_id', 'rating', 'review_text']].head())
