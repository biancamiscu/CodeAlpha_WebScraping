import pandas as pd
from textblob import TextBlob

from nltk.sentiment import SentimentIntensityAnalyzer
import matplotlib.pyplot as plt
import seaborn as sns

import nltk
nltk.download('vader_lexicon')

# Set Seaborn style
sns.set(style="whitegrid")

# 1. Load dataset
data = pd.read_csv("news_data.csv")

# 2. Initialize NLTK's VADER sentiment analyzer
sia = SentimentIntensityAnalyzer()

# 3. Function to classify sentiment
def classify_sentiment_vader(text):
    score = sia.polarity_scores(text)['compound']
    if score >= 0.05:
        return 'Positive'
    elif score <= -0.05:
        return 'Negative'
    else:
        return 'Neutral'

def classify_sentiment_textblob(text):
    polarity = TextBlob(text).sentiment.polarity
    if polarity > 0:
        return 'Positive'
    elif polarity < 0:
        return 'Negative'
    else:
        return 'Neutral'

# 4. Apply sentiment analysis
data['Sentiment_VADER'] = data['Title'].apply(classify_sentiment_vader)
data['Sentiment_TextBlob'] = data['Title'].apply(classify_sentiment_textblob)

# 5. Quick overview
print(data[['Title', 'Sentiment_VADER', 'Sentiment_TextBlob']])
print(data[['Title', 'Sentiment_VADER']])

# 6. Count of each sentiment category
vader_counts = data['Sentiment_VADER'].value_counts()
textblob_counts = data['Sentiment_TextBlob'].value_counts()

print("\nVADER Sentiment Counts:\n", vader_counts)
print("\nTextBlob Sentiment Counts:\n", textblob_counts)

# 7. Visualization of sentiment distribution
plt.figure(figsize=(8,5))
sns.countplot(x='Sentiment_VADER', data=data, palette='pastel',hue='Sentiment_VADER', dodge=False, legend=False)
plt.title("Sentiment distribution (VADER)")
plt.show()

plt.figure(figsize=(8,5))
sns.countplot(x='Sentiment_TextBlob', data=data, palette='muted',hue='Sentiment_TextBlob', dodge=False, legend=False)
plt.title("Sentiment distribution (TextBlob)")
plt.show()

#TextBlob
#Neutral titles are mostly informative or factual headlines, with no obvious emotional tone.
#TextBlob detects them as neutral because they do not contain strongly positive or negative words. 22/30

#Positive titles contain words implying progress, achievement, or innovation,
#which TextBlob interprets as slightly positive sentiment. 8/30

#TextBlob didn’t classify any titles as negative. 0/30

#VADER
#Majority are neutral, similar to TextBlob. VADER is slightly more conservative in detecting sentiment.

#Fewer positive than TextBlob, possibly because VADER weighs subjective language and emotive words,
#so only titles with clear positive language were counted.

#Example titles likely included words like “hackers stole” or “problems”, which VADER identifies as negative.

#Patterns and trends
#Most news headlines are factual, with low emotional content. This is typical for tech/news datasets.
#Short, concise headlines are usually classified as neutral unless they contain words indicating achievements,
#launches, or breakthroughs.