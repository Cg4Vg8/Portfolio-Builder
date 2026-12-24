<h1 align="center">Portfolio Optimizer</h1>

<p align="center">
<b>Build a portfolio from real market data, and see the risk you would actually run.</b><br>
Markowitz and Black-Litterman on the same exact engine, in Python.
</p>

<p align="center">
<a href="https://github.com/Cg4Vg8/Portfolio-Builder/actions/workflows/tests.yml"><img src="https://github.com/Cg4Vg8/Portfolio-Builder/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
<img src="https://img.shields.io/badge/python-3.13-2457b8" alt="Python 3.13">
<img src="https://img.shields.io/badge/app-Streamlit-2457b8" alt="Streamlit app">
</p>

<p align="center">
<a href="#what-it-does">What it does</a> ·
<a href="#quick-start">Quick start</a> ·
<a href="#how-the-numbers-are-checked">How the numbers are checked</a> ·
<a href="#documentation">Documentation</a> ·
<a href="#authors">Authors</a>
</p>

<p align="center"><img src="docs/images/frontier.png" width="920" alt="Efficient frontier with the capital market line, the minimum-variance and the maximum-Sharpe portfolios, and the figures of the selected portfolio"></p>
<p align="center"><sub>Five index ETFs in euro, December 2021 to December 2026, on past data:
the best Sharpe ratio is at 16.8% a year with a volatility of 14.6%.</sub></p>

## What it does

- **Finds the best portfolio exactly.** The efficient frontier is traced with the
  critical-line algorithm: every corner portfolio solves the optimality conditions
  exactly, with no grid of approximate solver calls. Weight limits and short selling are
  optional.
- **Weighs your opinions.** Black-Litterman starts from the returns the market implies
  and moves only where you disagree, by how sure you are. The app shows how much each
  view counts.
- **Shows the risk before you take it.** VaR and CVaR, the share of risk that each asset
  brings, and an out-of-sample test: weights set on the first 70% of the data, risk
  measured on the rest.
- **Ends with something you can buy.** 294 instruments (the stocks of the S&P 100,
  FTSE 100, DAX 40 and FTSE MIB, index ETFs, currencies and risk-free rates) in one
  currency, and weights turned into whole shares for your budget.

<table><tr>
<td width="50%" valign="top"><img src="docs/images/risk.png" alt="Weight and share of risk of each asset, and the correlation matrix"><br>
<sub>Where the risk comes from: the Italian index takes 53% of the capital and brings 63% of the risk.</sub></td>
<td width="50%" valign="top"><img src="docs/images/black-litterman.png" alt="Returns and weights of the market against those that follow from the views"><br>
<sub>The market against your views: one opinion on SAP takes it from 2% to 18% of the portfolio.</sub></td>
</tr></table>

## Quick start

With Python 3.13:

```bash
git clone https://github.com/Cg4Vg8/Portfolio-Builder.git
cd Portfolio-Builder
python -m venv .venv
.venv\Scripts\activate            # macOS and Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run ohlcv_app.py
```

Five index ETFs ship with the app, so the first frontier needs no download: open
**Markowitz**, press *Select all filtered*, then *Calculate frontier*. The stocks are in
the **Catalog** tab.

There is also a [live version](https://portfolio-builder-v1-0-0.streamlit.app), with
access on request.

## How the numbers are checked

Almost 1,000 tests run on every push, with no network: Yahoo Finance and the central banks
are replaced by [fakes](tests/conftest.py). Those on the financial results compare them
with an independent solution, or with a property that must hold:

| What is checked | Test |
|---|---|
| Every frontier point satisfies the optimality (KKT) conditions | [`test_every_point_is_kkt_certified`](tests/test_constraints.py) |
| The critical-line frontier equals the point-by-point solvers | [`test_cla_frontier_equals_the_point_by_point_engines`](tests/test_regressions_theory_audit.py) |
| Weight limits with short positions match Clarabel | [`test_cla_box_limits_with_short_positions_match_clarabel`](tests/test_regressions_theory_audit.py) |
| The minimum-variance portfolio matches an independent SLSQP solve | [`test_the_gmv_active_set_matches_an_independent_slsqp_solve`](tests/test_regressions_integrity_audit.py) |
| Risk contributions add up to the portfolio volatility | [`test_risk_contributions_add_up_to_the_volatility`](tests/test_portfolio_analytics.py) |
| CVaR is never below VaR, losses have one sign convention | [`test_sign_convention_and_cvar_at_least_var`](tests/test_regressions_stability_release.py) |
| Out-of-sample VaR re-estimates on the first part of the sample only | [`test_out_of_sample_var_reestimates_on_the_first_part`](tests/test_tab_markowitz.py) |
| With no views the Black-Litterman portfolio is the market | [`test_the_portfolio_follows_the_views_without_another_button`](tests/test_tab_black_litterman.py) |

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

## Under the hood

- **Estimates you can choose and inspect.** Expected returns from history, CAPM or a
  blend; covariance from the sample, Ledoit-Wolf shrinkage or an index model; daily or
  weekly returns according to when the markets close.
- **Data handled with care.** A price is stored only after its exchange closed, exchange
  rates are matched date by date, missing sessions are reported and never invented. A
  scheduled job refreshes the core series twice a day.
- **Fast.** Only the open page runs, results and charts are remembered, and every change
  made for speed was [measured before and after](docs/PERFORMANCE.md).
- **Private.** Each visitor has a separate space for imports, watchlists and portfolios,
  which can be exported and restored.

| Code | What it holds |
|---|---|
| [`app/`](app) | the pages, with their tables and charts |
| [`engine/`](engine) | estimates, critical-line algorithm, weight limits, Black-Litterman |
| [`data/`](data) | downloads, price cache, catalog, private spaces and backups |
| [`risk.py`](risk.py), [`risk_model.py`](risk_model.py) | VaR, CVaR and the risk reports |
| [`tests/`](tests) | the tests, with no network |

Built with Streamlit, NumPy, pandas, SciPy, Clarabel, Altair and Parquet.

## Documentation

| Guide | What it explains |
|---|---|
| [Features](docs/FEATURES.md) | what each page of the app does |
| [Expected returns](docs/CAPM.md) | history, CAPM and the blend of the two |
| [Covariance](docs/COVARIANCE.md) | sample, Ledoit-Wolf and index model |
| [Black-Litterman](docs/BLACK_LITTERMAN.md) | the model, with a worked example |
| [Architecture](docs/ARCHITECTURE.md) | modules, storage, privacy, updates |
| [Performance](docs/PERFORMANCE.md) | the measurements |
| [Changelog](CHANGELOG.md) | what changed, and why |

## Authors

- **Cosimo Gigante**: engine, app, data and tests ·
  [Website](https://cg4vg8.github.io) · [LinkedIn](https://www.linkedin.com/in/cosimogigante)
- **Luca Danciu** ([@lucadanciu](https://github.com/lucadanciu)): risk report and calibrated
  VaR (`risk_model.py`, `decay_calibration.py` and the reports in `risk.py`)

Developed within the Bocconi Students Quantitative Finance Association.

## Disclaimer

Estimates are model assumptions, not forecasts or investment advice. Market data come from
Yahoo Finance, the ECB and the Bank of England and may contain errors or gaps.
