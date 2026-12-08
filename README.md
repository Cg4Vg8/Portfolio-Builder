# Portfolio Optimizer

Streamlit app to build and test investment portfolios from market data:
Markowitz mean-variance optimization (historical, CAPM or hybrid expected
returns), Black-Litterman, constraints, risk measures and whole-share
allocation, on a local cache of Yahoo Finance histories.

Live app: https://portfolio-builder-v1-0-0.streamlit.app

## Features

- **Catalog** — 294 instruments with metadata only (S&P 100, DAX 40, FTSE MIB,
  FTSE 100 — all 100 members — plus core series); histories are downloaded on
  demand, or imported from your own CSV files (kept private).
- **Cache** — one shared copy of each public history, updated incrementally only
  when a new trading day is available; automatic update every day at 18:15
  and 22:45 Europe/Rome, after the European and the New York close (GitHub Actions).
- **Markowitz optimization** — efficient frontier, global minimum variance,
  maximum Sharpe ratio and capital market line for a risk-free rate (€STR, ^IRX,
  SONIA or custom); weight limits and short selling (Clarabel QP); VaR / CVaR;
  amounts and whole shares in the analysis currency (EUR, USD, GBP, …).
- **Expected returns** — historical arithmetic mean (default), **CAPM**
  (`r_f + β·ERP`, global IUSQ.DE or local ETF benchmarks on Adjusted Close: SXR8.DE, EXS1.DE, MIBA.MI,
  SXRW.DE, all five shipped with the app; weekly beta and historical ERP by default)
  or **Hybrid Historical–CAPM**; beta diagnostics, optional comparison. In
  Local mode a configured benchmark held as an asset (e.g. MIBA.MI) is its own
  benchmark (beta = 1), and a compact table shows every asset's benchmark and
  how it was assigned; overrides are optional. See [CAPM.md](CAPM.md).
- **My index groups** — private groups of your own (with an optional CAPM
  benchmark) and memberships, set after loading in the label editors or in
  Cache → My labels; shown as "(mine)" in the Index column and filter, kept in
  the workspace backup, never published.
- **Cache export** — Download Close, Download Adj Close, Download OHLCV + Adj +
  Div (wide CSV or ZIP); Adj Close is never replaced by Close (tickers without it
  are left out and listed; *Fetch / repair Adj Close* downloads it from Yahoo,
  CSV imports untouched, exchange and risk-free rates not applicable).
- **Black-Litterman** — market-implied prior from a reference portfolio,
  textbook or Bayesian views, posterior optimized with the same engine. See
  [BLACK_LITTERMAN.md](BLACK_LITTERMAN.md).
- **Watchlists, saved portfolios, Workspace Backup & Restore** — per user,
  isolated from other users; a backup is a ZIP you download and restore.

## Core data

`seed/` ships 13 read-only core series: 5 exchange rates (EURUSD, GBPUSD,
GBPEUR, GBPCHF, GBPJPY), 3 risk-free rates (€STR, ^IRX, SONIA) and five ETF benchmarks
(IUSQ.DE, SXR8.DE, EXS1.DE, MIBA.MI and SXRW.DE). Everything else is downloaded when you ask for it.

## Run locally

`requirements.txt` is the only runtime manifest (exact pins, also used by
Streamlit Community Cloud and the devcontainer).

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\streamlit run ohlcv_app.py
```

Tests (Python 3.13, no network: Yahoo is faked; also run by the *Tests*
GitHub Actions workflow on every push):

```powershell
.venv\Scripts\pip install -r requirements-dev.txt
.venv\Scripts\python -m pip check
.venv\Scripts\python -m pytest -q
```

Logging: one `portfolio_builder` logger tree, UTC timestamps, one line per
event (`storage.summary`, `app.start`, `download.summary`, …); e-mail
addresses, user spaces, absolute paths and secrets are redacted. Level from
`PORTFOLIO_LOG_LEVEL` (DEBUG, INFO — default —, WARNING, ERROR): DEBUG adds one
line per series and per downloaded ticker and the timing breakdown.

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — layers, modules, storage, locking
- [CAPM.md](CAPM.md) · [BLACK_LITTERMAN.md](BLACK_LITTERMAN.md) — models
- [CHANGELOG.md](CHANGELOG.md) — release history
- [CAPM_VALIDATION.md](CAPM_VALIDATION.md) · [LOCAL_VALIDATION.md](LOCAL_VALIDATION.md) — validation reports
- The **📖 README** tab inside the app explains every formula.

## Disclaimer

Estimates are model assumptions, not forecasts or investment advice. Market
data come from Yahoo Finance, the ECB and the Bank of England and may contain
errors or gaps.

Optional Markowitz [shrinkage estimators](SHRINKAGE.md): Ledoit–Wolf covariance and adjusted CAPM beta (both opt-in).
