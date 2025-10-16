import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#Task 2

# 1. Load the dataset
data = pd.read_csv("news_data.csv")

# 2. Basic dataset overview
print("Dataset shape:", data.shape)
print("\nFirst 5 rows:\n", data.head())
print("\nColumn data types:\n", data.dtypes)

# 3. Check for missing or duplicate values
print("\nMissing values per column:\n", data.isnull().sum())
print("\nNumber of duplicate rows:", data.duplicated().sum())

# 4. Basic descriptive statistics (only for numeric data, if any)
print("\nDescriptive statistics:\n", data.describe())

# 5. Text length analysis (since this dataset contains text)
data['Title_Length'] = data['Title'].apply(len)

# 6. Visualize the distribution of title lengths
plt.figure(figsize=(8,5))
sns.histplot(data['Title_Length'], bins=20, kde=True)
plt.title("Distribution of news title lengths")
plt.xlabel("Number of characters")
plt.ylabel("Frequency")
plt.show()

# 7. Find the longest and shortest titles
print("\nLongest title:\n", data.loc[data['Title_Length'].idxmax(), 'Title'])
print("\nShortest title:\n", data.loc[data['Title_Length'].idxmin(), 'Title'])

# 8. Identify common keywords in titles
from collections import Counter
import re

# Clean and split all words in titles
all_words = " ".join(data['Title']).lower()
all_words = re.findall(r'\b[a-z]{3,}\b', all_words)  # keep words with 3+ letters
word_freq = Counter(all_words)

# Show 10 most common words
print("\nTop 10 most frequent words in titles:")
for word, freq in word_freq.most_common(10):
    print(f"{word}: {freq}")

# 9. Simple bar plot of top 10 keywords
top_words = pd.DataFrame(word_freq.most_common(10), columns=['Word', 'Frequency'])

plt.figure(figsize=(8,5))
sns.barplot(x='Frequency', y='Word', data=top_words)
plt.title("Top 10 most common words in news titles")
plt.xlabel("Frequency")
plt.ylabel("Word")
plt.show()

# 10. Detect anomalies: extremely short or long titles
outliers = data[(data['Title_Length'] < 15) | (data['Title_Length'] > 120)]
print(f"\nPotential anomalies (very short or long titles): {len(outliers)}")
print(outliers[['Title', 'Title_Length']])