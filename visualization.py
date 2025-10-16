import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re
import plotly.express as px

# Set Seaborn style for better visuals
sns.set(style="whitegrid")

# 1. Load the dataset
data = pd.read_csv("news_data.csv")

# 2. Prepare additional columns for visualization
data['Title_Length'] = data['Title'].apply(len)

# 3. Basic statistics visualization
plt.figure(figsize=(8, 5))
sns.histplot(data['Title_Length'], bins=20, kde=True)
plt.title("Distribution of news title lengths", fontsize=14)
plt.xlabel("Title length (characters)")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# 4. Identify and visualize the top 10 most common words in titles
all_words = " ".join(data['Title']).lower()
all_words = re.findall(r'\b[a-z]{3,}\b', all_words)
word_freq = Counter(all_words)
top_words = pd.DataFrame(word_freq.most_common(10), columns=['Word', 'Frequency'])

plt.figure(figsize=(8, 5))
sns.barplot(x='Frequency', y='Word', data=top_words, palette="crest",hue='Word', dodge=False, legend=False)
plt.title("Top 10 most frequent words in titles", fontsize=14)
plt.xlabel("Frequency")
plt.ylabel("Word")
plt.tight_layout()
plt.show()

# 5. Boxplot to detect outliers in title lengths
plt.figure(figsize=(7, 4))
sns.boxplot(x=data['Title_Length'], color="skyblue")
plt.title("Boxplot of title lengths", fontsize=14)
plt.xlabel("Title length")
plt.tight_layout()
plt.show()

# 6. Relationship between title length and position in dataset
plt.figure(figsize=(8, 5))
sns.lineplot(x=range(len(data)), y=data['Title_Length'], marker="o", color="purple")
plt.title("Variation of title lengths across articles", fontsize=14)
plt.xlabel("Article index")
plt.ylabel("Title length")
plt.tight_layout()
plt.show()

# 7. Display summary insights
print("Average title length:", round(data['Title_Length'].mean(), 2))
print("Median title length:", data['Title_Length'].median())
print("\nTop 10 keywords visualized above represent the most common themes.")

# Histogram of title lengths
fig1 = px.histogram(data, x="Title_Length", nbins=20, title="Distribution of title lengths")
fig1.show()

# Top 10 most common words
fig2 = px.bar(top_words, x='Frequency', y='Word', orientation='h', title="Top 10 keywords")
fig2.show()
