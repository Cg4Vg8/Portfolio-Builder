# Portfolio Optimizer

[![Tests](https://github.com/Cg4Vg8/Portfolio-Builder/actions/workflows/tests.yml/badge.svg)](https://github.com/Cg4Vg8/Portfolio-Builder/actions/workflows/tests.yml)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue)
![Streamlit](https://img.shields.io/badge/streamlit-1.x-red)

Build an investment portfolio from real market data and see the risk you would
actually run. Two models on the same data: **Markowitz**, the best portfolio on
past returns, and **Black-Litterman**, which starts from the market and moves only
where you disagree with it.

[Live app](https://portfolio-builder-v1-0-0.streamlit.app) (access on request) ·
[Run it on your computer](#run-locally) · [How the models work](#documentation)

<p align="center"><img src="docs/images/frontier.png" width="720"
alt="Efficient frontier, capital market line, global minimum variance and maximum-Sharpe portfolios of five equity ETFs"></p>

## How to use it

1. **Catalog** — the 294 instruments start selected: filter them, or clear the
   selection and tick the ones you want, and press *Add to my cache*. You can also
   add any Yahoo Finance ticker or your own CSV files.
2. **Markowitz** — select the assets and press *Calculate frontier*. Move the target
   return or volatility along the frontier.
3. **Black-Litterman** — press *Calculate market-implied returns*, then write only
   the returns you disagree with: the portfolio follows as you type, and the app
   shows how much each opinion counts.
4. **Result** — weights, whole shares for your capital, VaR / CVaR, risk split and
   track record. Save it, and export your workspace to keep a copy.

## Highlights

- **Exact frontier, not a grid of solver calls.** The long-only efficient
  frontier is traced with the critical-line algorithm: every corner portfolio
  is an exact solution of the KKT conditions, and the points between corners
  are certified on the same segment. Where the path cannot be certified (for
  example a singular Σ on the free assets) the app falls back to
  point-by-point solvers (SLSQP, Clarabel).
- **Estimation you can choose and inspect.** Expected returns from history,
  CAPM or a blend; covariance from the sample, Ledoit-Wolf shrinkage or an
  index model (one global index or each market's own); daily or weekly
  returns chosen from the markets' closing times; prices converted to one
  analysis currency date by date.
- **The risk you would actually run.** Euler risk contributions, implied
  correlations, effective number of assets and diversification ratio;
  historical-simulation and parametric-normal VaR / CVaR, with an out-of-sample
  check that re-estimates on the first part of the sample and measures on the
  rest; whole-share allocation of a given capital.
- **Fast.** Sections are built only when opened, chart specs and metadata are
  remembered between reruns, and every speed change is measured before and
  after ([ARCHITECTURE.md](ARCHITECTURE.md)).

<table><tr>
<td><img src="docs/images/risk.png" alt="Risk split by asset and correlation heatmap"></td>
<td><img src="docs/images/track.png" alt="In-sample growth and drawdown against an equal-weight portfolio"></td>
</tr></table>

## How the numbers are checked

The whole test suite runs on every push (GitHub Actions, Python 3.13), with no network:
Yahoo Finance and the ECB are replaced by fakes in
[`tests/conftest.py`](tests/conftest.py). Among them:

| What is checked | Test |
|---|---|
| Every frontier point satisfies the KKT conditions | [`test_every_point_is_kkt_certified`](tests/test_constraints.py) |
| The critical-line frontier equals the point-by-point solvers | [`test_cla_frontier_equals_the_point_by_point_engines`](tests/test_regressions_theory_audit.py) |
| Weight limits with short positions match Clarabel | [`test_cla_box_limits_with_short_positions_match_clarabel`](tests/test_regressions_theory_audit.py) |
| The minimum-variance portfolio matches an independent SLSQP solve | [`test_the_gmv_active_set_matches_an_independent_slsqp_solve`](tests/test_regressions_integrity_audit.py) |
| CVaR is never below VaR, losses have one sign convention | [`test_sign_convention_and_cvar_at_least_var`](tests/test_regressions_stability_release.py) |
| Out-of-sample VaR re-estimates on the first part of the sample only | [`test_out_of_sample_var_reestimates_on_the_first_part`](tests/test_tab_markowitz.py) |
| With no views the Black-Litterman portfolio is the market | [`test_the_portfolio_follows_the_views_without_another_button`](tests/test_tab_black_litterman.py) |
| Risk contributions add up to the portfolio volatility | [`test_risk_contributions_add_up_to_the_volatility`](tests/test_portfolio_analytics.py) |

## Features

- **Catalog** — 294 instruments with metadata only (S&P 100, DAX 40, FTSE MIB,
  FTSE 100 — all 100 members — plus core series); histories are downloaded on
  demand, or imported from your own CSV files (kept private).
- **Cache** — one shared copy of each public history, updated incrementally only
  when a new trading day is available; the core series are updated twice a day, after
  18:15 and 22:45 Europe/Rome — the European and the New York close (GitHub Actions
  starts the job when it has room, usually within a few hours).
- **Markowitz optimization** — efficient frontier, global minimum variance,
  maximum Sharpe ratio and capital market line for a risk-free rate (€STR, ^IRX,
  SONIA or custom); weight limits and short selling (Clarabel QP); VaR / CVaR;
  amounts and whole shares in the analysis currency (EUR, USD, GBP, …).
- **Covariance** — sample (default), Ledoit–Wolf shrinkage or an index model
  with global or local indices, and an adjusted CAPM beta, all opt-in. See
  [COVARIANCE.md](COVARIANCE.md).
- **Expected returns** — historical arithmetic mean (default), **CAPM** (`r_f + β·ERP`,
  with one global benchmark or the one of each market, all shipped with the app) or
  **Hybrid Historical–CAPM**, with beta diagnostics. See [CAPM.md](CAPM.md).
- **My index groups** — private groups of your own, with an optional CAPM
  benchmark, usable in the *Index* filter and kept in the workspace backup.
- **Cache export** — Close, Adj Close or OHLCV + Adj + Div (wide CSV or ZIP); Adj
  Close is never replaced by Close: tickers without it are left out and listed.
- **Black-Litterman** — market-cap weights, market-implied returns and
  Bayesian absolute or relative views, optimized with the same engine; for each
  view its strength and the return it leads to, for each asset the weight against
  the market. See [BLACK_LITTERMAN.md](BLACK_LITTERMAN.md).
- **Watchlists, saved portfolios, Workspace Backup & Restore** — per user,
  isolated from other users; a backup is a ZIP you download and restore.

## Core data

`seed/` ships 13 read-only core series: 5 exchange rates (EURUSD, GBPUSD,
GBPEUR, GBPCHF, GBPJPY), 3 risk-free rates (€STR, ^IRX, SONIA) and five ETF benchmarks
(ACWI, OEF, EXS1.DE, MIBA.MI and CUKX.L). Everything else is downloaded when you ask for it.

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
- [CAPM.md](CAPM.md) · [BLACK_LITTERMAN.md](BLACK_LITTERMAN.md) ·
  [COVARIANCE.md](COVARIANCE.md) — models
- [CHANGELOG.md](CHANGELOG.md) — release history
- The **📖 README** tab inside the app explains every formula.

## Disclaimer

Estimates are model assumptions, not forecasts or investment advice. Market
data come from Yahoo Finance, the ECB and the Bank of England and may contain
errors or gaps.
