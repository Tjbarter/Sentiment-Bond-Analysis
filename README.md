# Sentiment-Bond-Analysis
Correlation analysis of FinBERT/BondBERT applied sentiment on bond market data

• Developed a transformer model ('BondBERT') to perform sentiment analysis on the UK bond market news articles by
fine-tuning a foundational financial language model.

• Processed and analysed two large datasets: UK bond market price data (2018-2025) and a corresponding corpus of
financial news.

• Engineered a custom training dataset by using GPT-4 to apply sentiment labels to ~20,000 bond-related news articles.

• Conducted statistical analysis using Pearson correlation tests to measure the relationship between daily news sentiment
and bond price changes.

• Benchmarked the custom 'BondBERT' model against the established FinBERT model to evaluate performance.


# Exploratory data analysis

Exploring the frequency of each traded bond instrument, for each given price.

Total trading volume visualised for the top 10 most liquid UK bonds.

<img width="899" height="594" alt="image" src="https://github.com/user-attachments/assets/e1a4113d-9970-4aaa-a8d8-f0454f5d72ac" />

<img width="1413" height="561" alt="image" src="https://github.com/user-attachments/assets/38d83d79-7065-40c0-a25d-35a8d205d124" />

# Directional accuracy results

When looking at UK-based news articles, BondBERT appeared to have a higher directional prediction accuracy than FinBERT:

<img width="1093" height="723" alt="image" src="https://github.com/user-attachments/assets/ac392ed4-ed2a-44ee-a3c8-1765aae1931e" />

<img width="1092" height="817" alt="image" src="https://github.com/user-attachments/assets/008fd907-50d4-4604-a41c-8eeddb071669" />

# Correlation graphs

With a rolling average of sentiment and log returned bond prices (7 days and 30 days), the correlation appears to be quite high for both BondBERT and FinBERT:

<img width="1087" height="745" alt="image" src="https://github.com/user-attachments/assets/d4787c81-200b-4384-a06f-357be3fa6ffc" />

<img width="1092" height="754" alt="image" src="https://github.com/user-attachments/assets/f1aa7bc2-6534-4b29-9ce4-0d49ba815d3e" />


# Predictive performance

The predictive performance of BondBERT was compared with FinBERT's using an LSTM, and providing the sentiment values from each as a feature before prediction:

<img width="1086" height="397" alt="image" src="https://github.com/user-attachments/assets/8623a99e-28da-4e22-973f-bfaf6a4093ed" />

