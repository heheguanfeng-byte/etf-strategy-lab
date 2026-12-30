# Strategy 7: Threshold Rebalancing 門檻再平衡
# Idea in one line: pick fixed slices (like a recipe), then mostly
# leave them alone. Only fix the slices when one grows/shrinks too
# far from its target. This forces 'sell high, buy low' gently.

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")          # save chart to a file; works without a screen
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Setup parameters -- change these and run again to experiment
MODE = "permanent"        # "permanent" (25/25/25/25) or "60_40"
SYMBOLS = ["2800.HK", "TLT", "GLD", "SHY"]   # used in permanent mode
STOCK, DEFENSIVE = "2800.HK", "SHY"          # used in 60_40 mode
INITIAL_CAPITAL = 100000  # starting money: HK$100,000
FEE_RATE = 0.0015         # 0.15% on the amount that changes hands
DOWNLOAD_START = "2008-01-01"  # start early: slices drift for years
TEST_START = "2015-01-01"
END_DATE = "2026-12-25"        # matches the report (data to 2026-12-24)
# Default = Pool A Permanent Portfolio, full period 2015-2026.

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


# 2. Set up the recipe (target slices) and the allowed drift bands.
#    Permanent: 25% each in stocks / long bonds / gold / short bonds.
#               Fix only if a slice leaves the 15%-35% band.
#    60/40:     60% stocks + 40% defensive. Fix if stocks leave 55%-65%
#               (the '5/25 rule' from the report, simplified to bands).
if MODE == "permanent":
    tickers = SYMBOLS
    target = np.array([0.25, 0.25, 0.25, 0.25])
    lower = np.array([0.15, 0.15, 0.15, 0.15])
    upper = np.array([0.35, 0.35, 0.35, 0.35])
else:
    tickers = [STOCK, DEFENSIVE]
    target = np.array([0.60, 0.40])
    lower = np.array([0.55, 0.35])
    upper = np.array([0.65, 0.45])

# 3. Download and line up prices
closes = {t: download(t)["Close"] for t in tickers}
prices = pd.DataFrame(closes).reindex(closes[tickers[0]].index).ffill().dropna()
rets = prices.pct_change().fillna(0).to_numpy()
idx = prices.index

# 4. Simulate. Start at the target recipe. Check only twice a year
#    (end of June and December): if any slice is outside its band,
#    reset everything to target the NEXT trading day; else do nothing.
#    Doing nothing most of the time = very few fees. In our test the
#    Permanent Portfolio on SPY rebalanced only 3 times in 12 years.
check_dates = {d for d in prices.groupby([idx.year, idx.month]).tail(1).index
               if d.month in (6, 12)}
w = np.zeros(len(tickers))
pending = target.copy()               # first buy, on day 1
out = np.zeros(len(idx)); turnover = np.zeros(len(idx))
for i in range(len(idx)):
    fee = 0.0
    if pending is not None:
        turn = np.abs(pending - w).sum()
        turnover[i] = turn
        fee = FEE_RATE * turn
        w = pending.copy(); pending = None
    day = float(w @ rets[i])
    out[i] = (1 - fee) * (1 + day) - 1
    if 1 + day > 0:
        w = w * (1 + rets[i]) / (1 + day)    # slices drift with prices
    if idx[i] in check_dates and w.sum() > 0:
        if np.any(w < lower) or np.any(w > upper):
            pending = target.copy()           # fix it tomorrow

# 5. Summary + chart. Buy & hold = hold only the stock ETF.
strategy_return = pd.Series(out, index=idx)
trade_days = int((pd.Series(turnover, index=idx).loc[TEST_START:] > 1e-9).sum())
name = "Permanent Portfolio 25/25/25/25" if MODE == "permanent" else "60/40 threshold"
show_results(name, strategy_return,
             prices[tickers[0]].pct_change().fillna(0), trade_days)
