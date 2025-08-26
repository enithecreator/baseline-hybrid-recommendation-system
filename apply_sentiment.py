import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

df = pd.read_csv('data/processed/clean_reviews.csv')

analyzer = SentimentIntensityAnalyzer()


df['sentiment_score'] = df['review_text'].apply(lambda x: analyzer.polarity_scores(x)['compound'])

df.to_csv('data/processed/sentiment_reviews.csv', index=False)

print("Sentiment scores added.")
print("Sample output:")
print(df[['rating', 'sentiment_score', 'review_text']].head(5))
