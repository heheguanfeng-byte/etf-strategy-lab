# etf-strategy-lab

My first GitHub repository: nine beginner-friendly ETF strategy backtests in Python, one standalone file per strategy. For learning only — not investment advice.

Nine small Python files, one per strategy. Each file stands alone:
it downloads prices, runs the strategy, prints what HK$100,000 became,
and saves a chart in the `charts/` folder. Read the comments top to
bottom — they explain *why* each step exists, in plain English.

## How to run one file

1. Install Python 3, then install the libraries once:

   ```bash
   pip install yfinance pandas numpy matplotlib
   ```

2. Run a file, for example:

   ```bash
   python 01_dual_moving_average.py
   ```

   You need an internet connection (prices come from Yahoo Finance).

3. To experiment, open the file and change the settings at the top —
   for example `SYMBOL = "SPY"` (US stocks) instead of `"2800.HK"`
   (Hong Kong), or a different `TEST_START` date — then run it again.

## What each file does (one line each)

| File | Strategy | One-line idea |
|---|---|---|
| `01_dual_moving_average.py` | Dual Moving Average 雙均線 | Hold while the 50-day average is above the 200-day average; else cash. |
| `02_bollinger_bands.py` | Bollinger Bands 保力加通道 | Buy an unusually big dip below the 20-day average; sell on the bounce back. |
| `03_dual_momentum.py` | Dual Momentum 雙動能 | Each month hold whichever did better over 12 months: stocks or safer bonds. |
| `04_donchian_breakout.py` | Donchian Breakout 唐奇安突破 | Buy a new 20-day high; sell below the 10-day low. (55/20 slow option inside.) |
| `05_rsi2_trend_filter.py` | RSI(2) 趨勢過濾 | Buy sharp 2-day dips only in an uptrend; sell days later. Watch the fees! |
| `06_inverse_volatility.py` | Inverse-Volatility 反波動率 | Hold 4 ETFs; calm ones get more money, jumpy ones get less. |
| `07_threshold_rebalancing.py` | Threshold Rebalancing 門檻再平衡 | Fixed slices (25/25/25/25, or 60/40 option); fix only when a slice drifts too far. |
| `08_grid_trading.py` | Grid Trading 網格 | Buy one slice per 4% fall, sell one per 4% rise, inside a range. |
| `09_value_averaging_scaled_dca.py` | Value Averaging / Scaled DCA 價值平均·智能定投 | Move cash into the ETF monthly: more after falls, less after rises. |

## Defaults and honesty notes

- Defaults match the report: Hong Kong pool (2800.HK), test period
  2015-01-01 to 2026-12-24, HK$100,000 start, 0.15% fee per buy/sell
  (Dual Momentum 0.05%), cash earns 0%. Earlier data is downloaded as
  "warm-up" so long averages are ready when the test starts.
- Every signal is decided on today's closing price and traded from
  tomorrow (`shift(1)`), so the backtest never uses future prices.
- Grid trading here checks daily closing prices only; real grid
  orders can fill during the day, so grid results are approximate.
- Value Averaging / Scaled DCA add **no extra money** after day 1;
  the HK$100,000 sits in a cash reserve and is moved in gradually.
- Yahoo Finance sometimes revises old adjusted prices slightly, so
  re-running can differ a little from the report (we saw this on
  files 04 and 05). The logic is identical to the tested code.
- Past performance does not predict future returns. This is for
  learning, not investment advice. 過去表現不代表將來回報，並非投資建議。
