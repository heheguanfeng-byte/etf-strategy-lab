# Strategy 6: Inverse-Volatility Weighting 反波動率加權
# Idea in one line: hold 4 different ETFs all the time, but give
# MORE money to the calm ones and LESS to the jumpy ones, so no
# single ETF can hurt you too much. Re-checked every month.

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")          # save chart to a file; works without a screen
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Setup parameters -- change these and run again to experiment
SYMBOLS = ["2800.HK", "TLT", "GLD", "SHY"]
#           HK stocks, long US bonds, gold, short US bonds (the calm one)
INITIAL_CAPITAL = 100000  # starting money: HK$100,000
FEE_RATE = 0.0015         # 0.15% on the amount that changes hands
DOWNLOAD_START = "2012-01-01"  # warm-up data
TEST_START = "2015-01-01"
END_DATE = "2026-12-25"        # matches the report (data to 2026-12-24)
VOL_WINDOW = 60           # measure jumpiness over the last 60 days
# Default = Pool A basket, full period 2015-2026, as in the report.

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


def simulate_weights(prices, targets):
    """Hold several ETFs at target weights (fractions that add up to 1).
    targets = {date: [weight1, weight2, ...]} decided BEFORE that date.
    Between changes, weights drift up/down with prices, like real holdings.
    A fee is charged on how much weight changes hands."""
    rets = prices.pct_change().fillna(0).to_numpy()
    idx, n, k = prices.index, len(prices), prices.shape[1]
    w = np.zeros(k)                       # start in cash
    out = np.zeros(n); turnover = np.zeros(n)
    target_by_pos = {idx.get_loc(d): np.array(v, dtype=float)
                     for d, v in targets.items() if d in idx}
    for i in range(n):
        fee = 0.0
        if i in target_by_pos:
            turn = np.abs(target_by_pos[i] - w).sum()
            turnover[i] = turn
            fee = FEE_RATE * turn
            w = target_by_pos[i].copy()
        day = float(w @ rets[i])          # portfolio return today
        out[i] = (1 - fee) * (1 + day) - 1
        if 1 + day > 0:
            w = w * (1 + rets[i]) / (1 + day)   # let weights drift
    trade_days = int((pd.Series(turnover, index=idx).loc[TEST_START:] > 1e-9).sum())
    return pd.Series(out, index=idx), trade_days


# 2. Download all 4 ETFs, lined up on the first ETF's trading days
closes = {}
for t in SYMBOLS:
    closes[t] = download(t)["Close"]
prices = pd.DataFrame(closes).reindex(closes[SYMBOLS[0]].index).ffill().dropna()
daily_returns = prices.pct_change()

# 3. At each month-end, measure each ETF's 'volatility' = how jumpy its
#    daily returns were over the last 60 days (standard deviation).
#    Weight = 1 / jumpiness, scaled so weights add up to 100%.
#    Example: if SHY is 10x calmer than stocks, it gets ~10x the weight.
#    That is why this portfolio is mostly in the calm bond ETF: very
#    steady, but it will never grow like stocks. That is the trade-off.
targets = {}
month_ends = prices.groupby([prices.index.year, prices.index.month]).tail(1).index
for date in month_ends:
    window = daily_returns.loc[:date].tail(VOL_WINDOW)
    if len(window) < VOL_WINDOW or window.isna().any().any():
        continue
    jumpiness = window.std().to_numpy()
    inv = 1 / jumpiness
    weights = inv / inv.sum()
    pos = prices.index.get_loc(date)
    if pos + 1 < len(prices):     # trade next day, not on the same close
        targets[prices.index[pos + 1]] = weights

# 4. Simulate, then summary + chart.
#    Buy & hold here = hold only the first ETF (2800.HK) the whole time,
#    so you can see the price of being calm: smaller falls, smaller gains.
strategy_return, trade_days = simulate_weights(prices, targets)
show_results("Inverse-Volatility basket " + "/".join(SYMBOLS),
             strategy_return, prices[SYMBOLS[0]].pct_change().fillna(0),
             trade_days)
