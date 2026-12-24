# Features

## The app in four steps

1. **Catalog**: the 294 instruments start selected. Filter them, or clear the selection
   and tick the ones you want, and press *Add to my cache*. You can also add any Yahoo
   Finance ticker or your own CSV files.
2. **Markowitz**: select the assets and press *Calculate frontier*. Move the target return
   or volatility along the frontier.
3. **Black-Litterman**: press *Calculate market-implied returns*, then write only the
   returns you disagree with. The portfolio follows as you type, and the app shows how
   much each opinion counts.
4. **Result**: weights, whole shares for your capital, VaR / CVaR, risk split and track
   record. Save it, and export your workspace to keep a copy.

The **README** tab of the app explains every formula.

## What each part does

- **Catalog**: 294 instruments with metadata only (S&P 100, DAX 40, FTSE MIB, all the 100
  members of the FTSE 100, and the core series). Histories are downloaded on demand, or
  imported from your own CSV files, which stay private.
- **Cache**: one shared copy of each public history, updated only when a new trading day
  is available. The core series are updated twice a day, after 18:15 and 22:45
  Europe/Rome, the European and the New York close (GitHub Actions starts the job when it
  has room, usually within a few hours).
- **Cache export**: Close, Adj Close or OHLCV + Adj + Div, as a wide CSV or a ZIP. Adj Close
  is never replaced by Close: tickers without it are left out and listed.
- **Markowitz**: efficient frontier, global minimum variance, maximum Sharpe ratio and
  capital market line for a risk-free rate (€STR, ^IRX, SONIA or your own); weight limits
  and short selling; VaR / CVaR; amounts and whole shares in the analysis currency (EUR,
  USD, GBP and others).
- **Expected returns**: historical arithmetic mean (default), CAPM (`r_f + β·ERP`, with one
  global benchmark or the one of each market, all shipped with the app) or a blend of the
  two, with beta diagnostics. See [CAPM.md](CAPM.md).
- **Covariance**: sample (default), Ledoit-Wolf shrinkage or an index model with global or
  local indices, and an adjusted CAPM beta. See [COVARIANCE.md](COVARIANCE.md).
- **Black-Litterman**: market-cap weights, market-implied returns, absolute or relative
  views, optimized with the same engine. For each view its strength and the return it leads
  to, for each asset the weight against the market. See
  [BLACK_LITTERMAN.md](BLACK_LITTERMAN.md).
- **Risk**: historical and parametric VaR / CVaR with an out-of-sample check, Euler risk
  contributions, implied correlations, effective number of assets, diversification ratio,
  growth and drawdown against an equal-weight portfolio.
- **My index groups**: private groups of your own, with an optional CAPM benchmark, usable
  in the *Index* filter and kept in the backup.
- **Watchlists, saved portfolios, Workspace Backup & Restore**: one separate space per
  user; a backup is a ZIP you download and restore.

## Core data

`seed/` ships 13 read-only series: five exchange rates (EURUSD, GBPUSD, GBPEUR, GBPCHF,
GBPJPY), three risk-free rates (€STR, ^IRX, SONIA) and five benchmark ETFs (ACWI, OEF,
EXS1.DE, MIBA.MI and CUKX.L). Everything else is downloaded when you ask for it.

Index members come from the index providers. For the FTSE 100 see the
[official constituents](https://www.londonstockexchange.com/en/indices/ftse-100/constituents)
and the [December 2026 review](https://www.lseg.com/en/media-centre/press-releases/ftse-russell/2026/ftse-uk-index-series-quarterly-review-december-2026),
effective from 21 December.

## Settings for whoever runs it

- `requirements.txt` is the only list of runtime packages, with exact versions: Streamlit
  Community Cloud, the dev container and the tests all use it.
- `OHLCV_USER_SPACE` gives a single-user installation one permanent private space (see
  [ARCHITECTURE.md](ARCHITECTURE.md)).
- `PORTFOLIO_LOG_LEVEL` sets the detail of the log: DEBUG, INFO (default), WARNING or ERROR.
  One line per event, in UTC; e-mail addresses, user spaces, absolute paths and secrets are
  removed.
