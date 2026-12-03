# Strategy comparison on a copy of the local cache

Command: `python.exe experiments\compare_strategies.py --exclude XEON.DE --tag no_XEON` · run 2026-12-02T23:29:27 · network disabled (sockets, Yahoo, ECB)

## Configuration

- Period 2021-11-27 → 2026-11-27; effective common sample 2021-11-30 → 2026-11-27 (1233 daily returns)
- Universe: 58 assets (every cached asset that is not an index or a currency, with >= 252 prices in the period and covering it (app rule)); excluded: ANT (not enough data: 6 days in the period, from 2026-11-19), EURUSD=X (currency), PIMCO-INCOME-OHLCV (not enough data: starts 2023-11-01, after the start date), PIMCO-INCOME-WITH-ADJ-DIV (not enough data: starts 2023-11-01, after the start date), SNDK (not enough data: starts 2025-02-13, after the start date), TBIL (not enough data: starts 2022-08-09, after the start date), USDEUR=X (currency), VANGUARD500-OHLCV (not enough data: starts 2023-11-01, after the start date), VANGUARD500-WITH-ADJ-DIV (not enough data: starts 2023-11-01, after the start date), ^GSPC (index (not investable; can be the benchmark)), ^IRX (index (not investable; can be the benchmark)), XEON.DE (excluded by the user (sensitivity run))
- Base EUR, Adj Close (Close where missing), benchmark ^892400-USD-STRD
- r_f: €STR — euro short-term rate, ECB data portal, EUR · latest value (2026-11-27), up to 2026-11-27 · 2.51% p.a. effective · overnight rate, simple interest act/360 → effective (1 + r/360)^365 − 1
- Constraints: long only, 0-100% per asset, fully invested, no cash, beta off
- Backtest: {"start": "2021-11-27", "end": "2026-11-27", "window_years": 3.0, "expanding": false, "freq": "quarterly", "cost_rate": 0.001, "initial": 10000.0, "execution": "signal at the close of d; execution at the next date with observed closes for all instruments traded"}
- Versions: {"python": "3.13.17", "numpy": "2.5.5", "pandas": "3.1.1", "scipy": "1.18.1", "pipeline": "3.0", "calc": "3.0"}
- Data read (archived): {"file": "compare_20261127_no_XEON_data.parquet", "rows": 1084398, "fingerprint": "ee4bb4fcde6dde96"}

## In-sample optimisation on the whole period

| Portfolio | μ̂ (arith.) | σ̂ | Sharpe ex ante | max w | 1/Σw² | Top 5 | solver |
|---|---|---|---|---|---|---|---|
| MaxSharpe-hist (current solver) | 36.8% | 15.2% | 2.26 | 27.4% | 7.4 | UNI.MI 27.4%, LLY 13.6%, ENI.MI 10.8%, WMT 9.4%, ABBV 9.4% | converged — global optimum (convex form y = κw, SLSQP, 1/1 starts converged) · unique (Σ positive definite) |
| MaxSharpe-hist (legacy solver) | 36.8% | 15.2% | 2.26 | 27.4% | 7.4 | UNI.MI 27.4%, LLY 13.6%, ENI.MI 10.8%, WMT 9.4%, ABBV 9.4% | converged — local optimum (SLSQP on the ratio (fallback), 10/10 starts converged) |
| MaxSharpe-BS | 23.9% | 14.0% | 1.53 | 20.2% | 9.5 | UNI.MI 20.2%, ENI.MI 12.2%, G.MI 10.7%, LLY 10.5%, WMT 9.4% | converged — global optimum (convex form y = κw, SLSQP, 1/1 starts converged) · unique (Σ positive definite) |
| MinVar | 9.2% | 9.5% | 0.71 | 61.5% | 2.5 | LQD 61.5%, G.MI 13.1%, ENI.MI 9.3%, JNJ 3.4%, A2A.MI 2.3% | converged — global optimum (SLSQP, convex problem, 9/9 starts converged) · unique (Σ positive definite) |

MaxSharpe-BS: shrinkage intensity w = 0.463 towards 12.48% p.a. (minimum-variance portfolio mean); r_f 2.48%.

## Betas vs the benchmark (EUR), daily vs weekly

European = EUR-denominated assets with suffix .MI/.DE/.PA; simple average of per-asset betas vs the benchmark in EUR over the effective sample

- European (A2A.MI, ENI.MI, G.MI, ISP.MI, UNI.MI): daily 0.47, weekly 0.59
- US: daily 1.21, weekly 1.18
- observations: 1233 daily, 260 weekly returns

## Out-of-sample backtest (corrected engine, same execution for all)

| Strategy | CAGR net | Vol realised | Sharpe OOS | MDD | Turnover Σ | Costs € | Exec. | Postp. | Canc. | Failed | Max w | 1/Σw² | Δw | Top 5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MinVar | 9.3% | 9.8% | 0.73 | 11.8% | 2.06 | 35 | 21 | 2 | 0 | 0 | 69.1% | 2.6 | 4.5% | LQD 60.1%, G.MI 13.1%, JNJ 6.1%, ENI.MI 5.9%, WMT 4.5% |
| EW | 25.2% | 18.4% | 1.19 | 21.2% | 2.11 | 49 | 21 | 2 | 0 | 0 | 1.8% | 57.5 | 0.2% | A2A.MI 1.7%, AAPL 1.7%, ABBV 1.7%, ACWI 1.7%, AMAT 1.7% |
| Benchmark (buy and hold) | 8.4% | 15.5% | 0.45 | 20.1% | — | — | — | — | — | — | — | — | — | — |
| MaxSharpe-hist | 19.2% | 20.8% | 0.84 | 28.0% | 6.65 | 172 | 21 | 2 | 0 | 0 | 46.5% | 5.7 | 29.6% | LLY 21.3%, UNI.MI 14.0%, TSLA 7.5%, ABBV 6.4%, XOM 5.5% |
| MaxSharpe-BS | 19.8% | 18.3% | 0.96 | 26.9% | 6.67 | 173 | 21 | 2 | 0 | 0 | 49.8% | 6.4 | 29.4% | LLY 19.2%, UNI.MI 11.2%, ABBV 7.3%, TSLA 6.2%, LQD 5.7% |
| MaxSharpe-hist-W | 17.1% | 21.4% | 0.74 | 31.6% | 7.09 | 170 | 21 | 2 | 0 | 0 | 34.8% | 6.6 | 32.3% | LLY 16.3%, UNI.MI 12.2%, NVDA 7.4%, XOM 6.0%, PM 5.7% |
| MinVar-W | 8.4% | 10.6% | 0.60 | 11.8% | 3.03 | 55 | 21 | 2 | 0 | 0 | 75.9% | 2.3 | 9.6% | LQD 64.5%, WMT 4.7%, ENI.MI 3.3%, UNH 3.3%, UNI.MI 2.9% |
| MaxSharpe-hist cost 0 | 19.4% | 20.8% | 0.85 | 27.9% | 6.65 | 0 | 21 | 2 | 0 | 0 | 46.5% | 5.7 | 29.6% | LLY 21.3%, UNI.MI 14.0%, TSLA 7.5%, ABBV 6.4%, XOM 5.5% |
| EW cost 0 | 25.3% | 18.4% | 1.20 | 21.2% | 2.12 | 0 | 21 | 2 | 0 | 0 | 1.8% | 57.5 | 0.2% | A2A.MI 1.7%, AAPL 1.7%, ABBV 1.7%, ACWI 1.7%, AMAT 1.7% |

Sharpe differences (Memmel z on daily excess returns; |z| < 1.96 = inconclusive):

- MaxSharpe-hist vs EW: z = -1.10 — inconclusive
- MinVar vs EW: z = -1.14 — inconclusive
- MaxSharpe-BS vs MaxSharpe-hist: z = 1.26 — inconclusive
- MaxSharpe-hist-W vs MaxSharpe-hist: z = -0.72 — inconclusive
- MinVar-W vs MinVar: z = -0.94 — inconclusive

## Legacy engine + legacy wiring + legacy solver (old defaults, cost 0)

| Series | CAGR | Vol | Sharpe | MDD |
|---|---|---|---|---|
| Strategy | 18.4% | 20.5% | 0.80 | 27.6% |
| Equal weight | 25.3% | 18.2% | 1.18 | 21.1% |
| Benchmark | 8.4% | 15.3% | 0.45 | 20.1% |

Elapsed: 70 s.
