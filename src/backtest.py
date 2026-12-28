import pandas as pd

px = pd.read_parquet("data/prices.parquet")
ret = px.pct_change().dropna()
beta = pd.read_parquet("data/beta.parquet")
z = pd.read_parquet("data/zscores.parquet")
sectors = ret[z.columns]

pos = z * float("nan")
pos[z * z.shift(1) <= 0] = 0         
pos[z > 2] = -1
pos[z < -2] = 1
pos = pos.ffill().fillna(0)           

w = pos / len(z.columns)
spy_w = -(w * beta).sum(axis=1)

w, spy_w = w.shift(2), spy_w.shift(2)
gross = (w * sectors).sum(axis=1) + spy_w * ret["SPY"]

traded = w.diff().abs().sum(axis=1) + spy_w.diff().abs()
net = gross - traded * 0.0005

r = net.loc[z.first_valid_index():"2019-12-31"]
equity = (1 + r).cumprod()
print("Sharpe:", r.mean() / r.std() * 252**0.5)
print("Total return:", equity.iloc[-1] - 1)
print("Max drawdown:", (equity / equity.cummax() - 1).min())
net.to_frame("net").to_parquet("data/returns.parquet")