# Strategy 9: Value Averaging / Scaled DCA 價值平均 · 智能定投
# Idea in one line: do not invest all HK$100,000 at once. Keep it
# in a cash reserve and move it into the ETF month by month --
# MORE after falls, LESS after rises. No extra money is added
# later, so the final value is fair to compare with buy & hold.
# This mainly protects you from bad timing and bad nerves at the
# start; once fully invested, you simply own the ETF.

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
MODE = "value_averaging"  # or "scaled_dca"
MONTHLY_STEP = 10000      # value averaging: target grows HK$10k/month
BASE_MONTHLY = 8000       # scaled DCA: normal monthly buy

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


# 2. Download data. We need the 200-day average for scaled DCA, which
#    is why DOWNLOAD_START is earlier than TEST_START (warm-up).
df = download(SYMBOL)
close_all = df["Close"]
sma200_all = close_all.rolling(200).mean()
close = close_all.loc[TEST_START:]

# 3. Simulate month by month, holding real cash + real shares.
#    Trade on the first trading day of each month.
#    value_averaging: target value of holdings = HK$10k, 20k, 30k...
#      up to HK$100k in month 10, then stays at HK$100k target.
#      Below target -> buy the difference. Above target -> sell excess.
#      (Keeping the target at HK$100k after month 10 is our documented
#      adaptation for long tests; it trims gains into cash in bulls.)
#    scaled_dca: buy HK$8,000 x 1.5 if price is below its 200-day
#      average (cheap), x 0.5 if more than 10% above it (expensive),
#      else x 1.0. Never sells. Stops when the cash reserve runs out.
trade_dates = set(close.groupby([close.index.year, close.index.month]).head(1).index)
cash, shares = float(INITIAL_CAPITAL), 0.0
month_no = 0
prev_equity = float(INITIAL_CAPITAL)
prev_close = prev_sma = np.nan   # month 1 uses the normal amount
out = np.zeros(len(close)); turnover = np.zeros(len(close))
total_bought = 0.0
for i, (date, price) in enumerate(close.items()):
    if date in trade_dates:
        month_no += 1
        trade = 0.0
        if MODE == "value_averaging":
            target = min(MONTHLY_STEP * month_no, INITIAL_CAPITAL)
            trade = target - shares * price      # + buy / - sell
            if trade > 0:
                trade = min(trade, cash / (1 + FEE_RATE))
                cash -= trade * (1 + FEE_RATE); shares += trade / price
                total_bought += trade
            elif trade < 0:
                trade = max(trade, -shares * price)
                cash += -trade * (1 - FEE_RATE); shares += trade / price
        elif cash > 0:  # scaled_dca (never sells; stops when cash is gone)
            if pd.isna(prev_sma):
                mult = 1.0
            elif prev_close < prev_sma:
                mult = 1.5
            elif prev_close > 1.10 * prev_sma:
                mult = 0.5
            else:
                mult = 1.0
            trade = min(BASE_MONTHLY * mult, cash / (1 + FEE_RATE))
            cash -= trade * (1 + FEE_RATE); shares += trade / price
            total_bought += trade
        equity_now = cash + shares * price
        turnover[i] = abs(trade) / equity_now if equity_now > 0 else 0
    equity = cash + shares * price
    out[i] = equity / prev_equity - 1
    prev_equity = equity
    prev_close = price; prev_sma = sma200_all.loc[date]

# 4. Summary + chart
strategy_return = pd.Series(out, index=close.index)
trade_days = int((pd.Series(turnover, index=close.index) > 1e-9).sum())
name = "Value Averaging" if MODE == "value_averaging" else "Scaled DCA"
show_results(f"{name} on {SYMBOL}", strategy_return,
             close_all.pct_change().fillna(0), trade_days,
             extra=f"Total bought: HK${total_bought:,.0f} | "
                   f"cash left at end: HK${cash:,.0f} (no extra money was added).")
