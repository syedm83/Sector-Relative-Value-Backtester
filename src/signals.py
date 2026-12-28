import pandas as pd

px = pd.read_parquet("data/prices.parquet")
ret = px.pct_change().dropna()         

spy = ret["SPY"]
sectors = ret.drop(columns="SPY")

#first, check betas from 60 days while skipping current day so we use 'yesterday's' beta values
beta = sectors.rolling(60).cov(spy).div(spy.rolling(60).var(), axis=0).shift(1)

#unexplained move = actual - expected
resid = sectors - beta.mul(spy, axis=0)

#add up the last 5 days
gap = resid.rolling(5).sum()

#z-score, or how unusual this gap is compared with recent ones
z = (gap - gap.rolling(60).mean()) / gap.rolling(60).std()

beta.to_parquet("data/beta.parquet")
z.to_parquet("data/zscores.parquet")
print(z.tail())

#run w/ python src/signals.py