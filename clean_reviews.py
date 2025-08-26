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


df = df[df['review_text'].notnull() & (df['review_text'].str.strip() != '')]


user_counts = df['user_id'].value_counts()
active_users = user_counts[user_counts >= 20].index
df = df[df['user_id'].isin(active_users)]


book_counts = df['book_id'].value_counts()
popular_books = book_counts[book_counts >= 50].index
df = df[df['book_id'].isin(popular_books)]


df = df[['user_id', 'book_id', 'rating', 'review_text']]


df.to_csv('data/processed/clean_reviews.csv', index=False)
print("Cleaned dataset saved to data/processed/clean_reviews.csv")
print("Final shape:", df.shape)
