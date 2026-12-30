# Strategy 8: Grid Trading 網格交易
# Idea in one line: split money into 10 slices. Every time price
# falls one 'step' (4%), buy one more slice. Every time it rises
# one step, sell one slice. Like fishing nets at different depths:
# great when price swims up and down in a range, bad in a strong
# trend (you sell everything, then watch it keep rising).
# SIMPLIFICATION: real grid trading uses limit orders that can fill
# during the day. This script checks the daily closing price only
# and trades the next day, so results are approximate.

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
TRANCHES = 10             # split capital into 10 equal slices
STEP = 0.04               # one grid step = 4% price move
START_EXPOSURE = 0.5      # start with 50% invested, 50% cash
# Grid worked best on FXI (China) in our test: try SYMBOL = "FXI".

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


# 2. Download data. Grid starts fresh at TEST_START (its 'anchor' price
#    is the closing price just before the test starts). Choosing the
#    anchor/range is the whole game -- and in a backtest we choose it
#    with hindsight, so be extra careful trusting grid results.
df = download(SYMBOL)
close_all = df["Close"]
close = close_all.loc[TEST_START:]
anchor = float(close_all.loc[:TEST_START].iloc[-1])  # last close before test
print(f"Grid anchor price: {anchor:.2f}  (range about +/-20%: "
      f"{anchor*0.8:.2f} to {anchor*1.2:.2f})")

# 3. Simulate day by day.
#    level = how many 4% steps price is above (+) or below (-) anchor.
#    Target invested = 50% - level/10, kept between 0% and 100%.
#    So: price falls 4% -> invest 60%; falls 20% -> 100% invested.
#        price rises 4% -> invest 40%; rises 20% -> 0%, all cash.
#    Decisions use today's close and are traded the NEXT day.
prices = close.to_numpy()
out = np.zeros(len(prices)); turnover = np.zeros(len(prices))
exposure = START_EXPOSURE
pending = START_EXPOSURE               # first buy, on day 1
prev_price = anchor
for i in range(len(prices)):
    fee = 0.0
    if pending is not None:
        turn = pending if i == 0 else abs(pending - exposure)
        turnover[i] = turn
        fee = FEE_RATE * turn
        exposure = pending; pending = None
    day = prices[i] / prev_price - 1
    out[i] = (1 - fee) * (1 + exposure * day) - 1
    prev_price = prices[i]
    level = np.floor(np.log(prices[i] / anchor) / np.log(1 + STEP))
    target = float(np.clip(START_EXPOSURE - level / TRANCHES, 0, 1))
    if abs(target - exposure) > 1e-9:
        pending = target

# 4. Summary + chart. Note: strategy_return already starts at TEST_START,
#    and show_results() slices from TEST_START, which is fine.
strategy_return = pd.Series(out, index=close.index)
trade_days = int((pd.Series(turnover, index=close.index) > 1e-9).sum())
show_results(f"Grid trading on {SYMBOL}", strategy_return,
             close_all.pct_change().fillna(0), trade_days,
             extra=f"Final invested share: {exposure:.0%} "
                   f"(0% = price rose out of the grid; you sat in cash).")
