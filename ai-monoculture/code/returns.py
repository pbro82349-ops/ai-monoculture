"""
AI Monoculture study: 3-month returns. Run this about 3 months after collection day.

    python3 returns.py

Reads data/stocks.csv, gets each stock's price on collection day and today,
and the same for SPY (the S&P 500 fund). Saves data/returns.csv.
"""
import datetime as dt
import os

import pandas as pd
import yfinance as yf

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


def main():
    stocks = pd.read_csv(os.path.join(DATA, "stocks.csv"))
    start = pd.Timestamp(stocks["date"].iloc[0])
    end = pd.Timestamp(dt.date.today())
    if (end - start).days < 85:
        print(f"Only {(end - start).days} days since collection day. Wait until about "
              f"{(start + pd.Timedelta(days=91)).date()} and run again.")
        return
    symbols = [t.replace(".", "-") for t in stocks["ticker"]] + ["SPY"]
    px = yf.download(symbols, start=start - pd.Timedelta(days=7), end=end + pd.Timedelta(days=1),
                     auto_adjust=True, progress=False)["Close"]   # adjusted for dividends and splits
    first = px.loc[:start].iloc[-1]      # last close on or before collection day
    last = px.iloc[-1]                   # latest close
    spy = last["SPY"] / first["SPY"] - 1
    rows = []
    for t, s in zip(stocks["ticker"], symbols[:-1]):
        ret = last.get(s) / first.get(s) - 1 if s in px else None
        rows.append({"ticker": t, "start": str(start.date()), "end": str(px.index[-1].date()),
                     "return": ret, "spy_return": spy,
                     "excess_return": None if ret is None else ret - spy})
    pd.DataFrame(rows).to_csv(os.path.join(DATA, "returns.csv"), index=False)
    print(f"Saved data/returns.csv ({px.index[-1].date()}). SPY return: {spy:.1%}")


if __name__ == "__main__":
    main()
