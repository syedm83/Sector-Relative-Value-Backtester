from pathlib import Path                
import yfinance as yf                   
import matplotlib.pyplot as plt         

tickers = "SPY XLB XLE XLF XLI XLK XLP XLU XLV XLY".split()

px = yf.download(tickers, start="2014-01-01", auto_adjust=True)["Close"]

print(px.head())                        
print(px.isna().sum())                  

Path("data").mkdir(exist_ok=True)
px.to_parquet("data/prices.parquet")

(px / px.iloc[0]).plot(figsize=(10, 6), title="Growth of $1")
plt.savefig("data/prices.png")

#run w/ python src/download.py