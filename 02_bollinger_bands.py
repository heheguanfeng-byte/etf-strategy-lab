# Strategy 2: Bollinger Bands 保力加通道
# Idea in one line: buy when price falls unusually far below its
# recent average (a stretched rubber band), sell when it bounces
# back to the average. This is 'buy the dip', with a rule.

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")          # save chart to a file; works without a screen
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Setup parameters -- change these and run again to experiment
SYMBOL = "2800.HK"        # Tracker Fund of Hong Kong (try "SPY" for US)
INITIAL_CAPITAL = 100000  # starting money: HK$100,000
FEE_RATE = 0.0015         # 0.15% fee every time we buy or sell
DOWNLOAD_START = "2012-01-01"  # extra early data = warm-up for averages
TEST_START = "2015-01-01"      # we only count results from here
END_DATE = "2026-12-25"        # matches the report (data to 2026-12-24)
# Default = Pool A (Hong Kong), full period 2015-2026, as in the report.
WINDOW, N_SD = 20, 2.0    # 20-day average, band = 2 standard deviations

# ----------------------------------------------------------------------
# Helper functions (the same small toolbox in every file)
# ----------------------------------------------------------------------
def download(ticker):
    """Download daily prices. auto_adjust=True means prices already
    include dividends and splits, so returns are total returns."""
    df = yf.download(ticker, start=DOWNLOAD_START, end=END_DATE,
                     auto_adjust=True, progress=False)
    if df.empty:
        raise SystemExit(f"No data for {ticker}. Check the ticker / internet.")
    if isinstance(df.columns, pd.MultiIndex):   # newer yfinance format
        df.columns = df.columns.get_level_values(0)
    df.index = pd.DatetimeIndex(df.index).tz_localize(None)
    return df[["Open", "High", "Low", "Close"]].dropna(subset=["Close"])


def worst_fall(equity):
    """Worst fall from a previous peak, in %. Example: -30 means at the
    worst moment the money was 30% below its earlier highest value."""
    return (equity / equity.cummax() - 1).min() * 100


def show_results(name, strategy_returns, bh_returns, trade_days, extra=""):
    """Turn daily returns into money, print a simple summary, save a chart.
    Only the test period (from TEST_START) is counted. Earlier downloaded
    data is just 'warm-up' so averages like the 200-day average are ready."""
    r = strategy_returns.loc[TEST_START:].fillna(0)
    bh = bh_returns.loc[TEST_START:].fillna(0)
    equity = INITIAL_CAPITAL * (1 + r).cumprod()
    bh_equity = INITIAL_CAPITAL * (1 + bh).cumprod()
    print(f"\n=== {name} ===")
    print(f"Test period:            {r.index[0].date()} to {r.index[-1].date()}")
    print(f"Strategy:  HK${INITIAL_CAPITAL:,.0f} became HK${equity.iloc[-1]:,.0f} "
          f"({(equity.iloc[-1]/INITIAL_CAPITAL-1)*100:+.1f}%)")
    print(f"Buy & hold: HK${INITIAL_CAPITAL:,.0f} became HK${bh_equity.iloc[-1]:,.0f} "
          f"({(bh_equity.iloc[-1]/INITIAL_CAPITAL-1)*100:+.1f}%)")
    print(f"Worst fall from peak:   strategy {worst_fall(equity):.1f}%  |  "
          f"buy & hold {worst_fall(bh_equity):.1f}%")
    print(f"Days with a trade:      {int(trade_days)}")
    if extra:
        print(extra)
    chart_dir = Path(__file__).parent / "charts"
    chart_dir.mkdir(exist_ok=True)
    plt.figure(figsize=(12, 6))
    plt.plot(bh_equity, label="Buy & hold", alpha=0.7)
    plt.plot(equity, label=name, linewidth=2)
    plt.title(f"HK${INITIAL_CAPITAL:,.0f} backtest: {name}")
    plt.ylabel("Portfolio value (HK$)")
    plt.legend(); plt.grid(True, alpha=0.3)
    out = chart_dir / (Path(__file__).stem + ".png")
    plt.savefig(out, dpi=120, bbox_inches="tight")
    print(f"Chart saved to: {out}")
    # plt.show()   # uncomment this line if you run it on your own computer
    return equity, bh_equity


def binary_returns(close, position):
    """Position 1 = fully invested in the ETF, 0 = all cash (cash earns 0%).
    A fee is charged every time the position changes."""
    market_return = close.pct_change().fillna(0)
    trades = position.diff().abs().fillna(0)          # 1 on buy/sell days
    strategy_return = (1 - trades * FEE_RATE) * (1 + position * market_return) - 1
    trade_days = int(trades.loc[TEST_START:].sum())
    return strategy_return, market_return, trade_days


# 2. Download data
df = download(SYMBOL)
close = df["Close"]

# 3. Build the bands: a middle line (20-day average) and a lower line
#    2 standard deviations below it. 'Standard deviation' just measures
#    how much the price normally wiggles. Below the lower line = an
#    unusually big fall compared with normal wiggling.
df["SMA_20"] = close.rolling(WINDOW).mean()
df["STD_20"] = close.rolling(WINDOW).std()
df["Lower"] = df["SMA_20"] - N_SD * df["STD_20"]

# 4. Walk through history day by day. We need memory: are we already
#    holding? Buy only if we are in cash and price < lower band.
#    Sell only if we are holding and price is back at/above the middle.
signal, holding = [], False
for price, lower, middle in zip(close, df["Lower"], df["SMA_20"]):
    if pd.isna(lower):
        holding = False
    elif not holding and price < lower:
        holding = True
    elif holding and price >= middle:
        holding = False
    signal.append(1 if holding else 0)
# shift(1): decide on today's close, trade from tomorrow (no cheating)
position = pd.Series(signal, index=close.index).shift(1).fillna(0)

# 5. Returns minus fees, then summary + chart
strategy_return, market_return, trade_days = binary_returns(close, position)
show_results(f"Bollinger Bands on {SYMBOL}",
             strategy_return, market_return, trade_days,
             extra="Warning from the test: in a real crash, 'cheap' can keep "
                   "getting cheaper (2800.HK fell 25% in the 2007-09 window).")
