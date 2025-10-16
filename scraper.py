import requests
from bs4 import BeautifulSoup
import pandas as pd

# 1. Target URL
url = "https://news.ycombinator.com/"

# 2. Send an HTTP request to the page
response = requests.get(url)
if response.status_code != 200:
    print(f"Error while accessing the page: {response.status_code}")
    exit()

# 3. Parse the HTML content
soup = BeautifulSoup(response.text, 'html.parser')

# 4. Extract titles and links
titles = []
links = []

for item in soup.select(".storylink, .titleline > a"):
    titles.append(item.text)
    links.append(item.get("href"))

# 5. Create a DataFrame
data = pd.DataFrame({
    "Title": titles,
    "Link": links
})

# 6. Save the scraped data to a CSV file
data.to_csv("news_data.csv", index=False, encoding="utf-8")
print("✅ Data successfully saved to 'news_data.csv'")
