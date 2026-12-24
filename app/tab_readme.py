"""README tab (imported only when the tab is open)."""
import re
from pathlib import Path

import streamlit as st

GUIDES = "https://github.com/Cg4Vg8/Portfolio-Builder/blob/main/docs/"

# Map of the app shown in the README: keep it in step with the tabs
APP_MAP = """\
PORTFOLIO OPTIMIZER
│
├── CATALOG
│   ├── Asset catalog (metadata only, nothing downloaded to browse it)
│   │   ├── Search · filters (empty = all; OR within, AND
│   │   │   between): index (S&P 100, DAX 40, FTSE MIB,
│   │   │   FTSE 100), country, sector, currency, asset
│   │   │   class, cache status
│   │   ├── Status: Not downloaded · Available in shared storage · In my cache
│   │   │   · More history needed · Imported (private) · Partially available
│   │   │   · Update due · No data yet · Stale · Update failed
│   │   ├── Table with a Select tick: at the start all the rows shown,
│   │   │   then your choice (kept across filters)
│   │   ├── Select all filtered · Clear selection · N selected
│   │   │   · network requests
│   │   ├── Historical coverage: 1 · 3 · 5 · 10 (default) · 20 years
│   │   │   · Full history
│   │   │   · Custom date range (start and end)
│   │   ├── Show charts and detailed information after download/import
│   │   │   (off by default)
│   │   └── Add to my cache · Add to watchlist
│   ├── Add custom ticker(s): typed and/or from a file (CSV or text) · Load
│   │   ├── Off: progress bar, then downloaded · already available
│   │   │   · failed · time
│   │   └── On: last-day table; per ticker chart, dividends, history
│   │       (built when opened)
│   ├── Name, type, currency, sector (checked vs Yahoo)
│   └── Not on Yahoo Finance? Import CSV histories (private to you)
│
├── CACHE (my cache: Core · Personal · Imported)
│   ├── Metrics: assets · core / personal / imported · not up to date · auto-updated
│   │   · storage (mine) · storage (on the server)
│   ├── Search · Reset · Sort (several levels) · Show only · Filter by column
│   ├── Table (tick rows · Select all filtered · Clear selection)
│   │   · category, coverage, stored range, freshness, last update,
│   │     auto update
│   ├── Ticker list: CSV, one column (tickers shown)
│   ├── My labels: name, type, currency, country, sector and industry
│   ├── Actions on the selected rows
│   │   ├── Update selected · Download full history · Extend history
│   │   ├── Remove from my cache · Add to watchlist
│   │   ├── Enable / disable auto update
│   │   ├── Download Close · Adj Close · OHLCV + Adj + Div (wide CSV or ZIP)
│   │   ├── Fetch / repair Adj Close
│   │   └── Update options
│   ├── Market data updates: last run, outcome per asset
│   ├── Workspace Backup & Restore (JSON configuration · ZIP with my data)
│   └── Clear my cache (core data protected)
│
├── WATCHLISTS
│   ├── A. Select a watchlist (or + New watchlist…)
│   ├── B. Assets: one table of the catalog
│   │   (ticker · name · currency · cache)
│   ├── C. Save · Rename · Delete · Download missing data
│   │   · Open in Markowitz or Black-Litterman
│   └── Import / export (JSON · CSV)
│
├── MARKOWITZ OPTIMIZATION
│   ├── Data
│   │   ├── Start date · end date · analysis currency
│   │   ├── Investment Universe (empty by default)
│   │   │   ├── Asset selection: Manual · Saved watchlist
│   │   │   │   · Saved portfolio
│   │   │   ├── Missing data: Download missing data
│   │   │   │   · Use the available ones only
│   │   │   ├── Table of the cached assets (filters keep the selection)
│   │   │   ├── Save as watchlist
│   │   │   └── Available · selected · missing · eligible
│   │   │       · excluded (with the reason)
│   │   ├── Risk-free rate: cached series (default for the currency) or Custom
│   │   └── Calculate frontier (disabled, with the reason, until it can run)
│   ├── Data and method (collapsible)
│   │   ├── Effective period · common returns · r_f
│   │   ├── Estimated return, volatility, Sharpe per asset
│   │   └── Annualised covariance matrix
│   ├── Efficient frontier
│   │   ├── Risk–return chart: assets · efficient branch · r_f
│   │   │   · capital market line · global minimum variance
│   │   │   · max Sharpe (optimal) · selected portfolio
│   │   └── Zoom: volatility range · return range
│   ├── Selected portfolio (beside the chart)
│   │   ├── Estimated annual return · volatility · Sharpe ratio
│   │   ├── Target annual return: bar + typed value
│   │   │   (on the CML, starts at max Sharpe)
│   │   ├── Target annual volatility: bar + typed value (all four in step)
│   │   └── Optimal portfolio (max Sharpe)
│   ├── Allocation
│   │   ├── Capital (default 10,000) · whole / fractional shares
│   │   ├── Table: asset | weight | amount | price | shares
│   │   │   | actual amount | actual weight (assets held only, total)
│   │   └── Download this table (CSV)
│   ├── Portfolio analytics (built when opened): risk split
│   │   · correlations · track record
│   ├── VaR and CVaR of the selected portfolio
│   │   ├── Historical / parametric normal · confidence · horizon (days)
│   │   └── In % and in the analysis currency · loss distribution
│   └── Save portfolio (name · Save) → Saved portfolios
│
├── BLACK-LITTERMAN OPTIMIZATION
│   ├── Select assets, dates, currency and risk-free rate
│   │   · missing data: Download missing data
│   │   · Use the available ones only
│   ├── Market capitalizations · Model settings (δ, τ, covariance)
│   ├── Calculate market-implied returns
│   ├── Absolute and relative views → What your views change (strength of each)
│   ├── Constraints · objective: the portfolio follows the views as you type
│   ├── Returns and weights: market against yours (table and chart)
│   └── Frontier, amounts and shares, analytics, VaR / CVaR, save
│
├── SAVED PORTFOLIOS
│   ├── For each saved portfolio (read only when its panel is opened)
│   │   ├── Original saved results: return · volatility · Sharpe
│   │   │   · period · table
│   │   ├── Table (CSV) · Portfolio (JSON)
│   │   ├── Recalculate using current data (opens the Markowitz tab)
│   │   └── Delete
│   └── Import / export: all portfolios (JSON)
│       · import one or more JSON files
│
└── README
    ├── 1. Map of the app (this tree)
    ├── 2. Catalog — how it works
    ├── 3. Adj Close — backward adjustment
    ├── 4. Cache — how it works
    ├── 5. Watchlists — how it works
    ├── 6. Markowitz optimization — how it works
    └── 7. Black-Litterman — how it works
"""


def _doc(name: str) -> str:
    """A guide of docs/ without its title (the section has one), with smaller headings and
    links to the other guides on GitHub. Read at every run, so that a new version of a
    guide shows at once, also when no module changed."""
    text = (Path(__file__).parents[1] / "docs" / name).read_text(encoding="utf-8")
    text = re.sub(r"\A# .*\n+", "", text)
    text = re.sub(r"^#+ ", "#### ", text, flags=re.M)
    return re.sub(r"\]\((\w+\.md)\)", rf"]({GUIDES}\1)", text)


def render():
    st.write("## README")
    st.info(
        """**Start here**
1. **Catalog** — every asset shown starts selected: filter the table, or press *Clear selection* and tick
   the ones you want, then *Add to my cache*.
2. **Markowitz** — select them and press *Calculate frontier*: the best portfolio on past data.
3. **Black-Litterman** — start from the market instead, and write only what you disagree with.
4. **Save** the portfolio, and keep a copy of your work with **Cache → Workspace Backup & Restore**: on the
   published app a restart can delete private data."""
    )
    st.markdown(":blue-badge[:material/show_chart: Exact critical-line frontier] "
                ":green-badge[:material/verified: KKT-certified optima] "
                ":violet-badge[:material/blur_on: Ledoit-Wolf & index-model covariance] "
                ":orange-badge[:material/currency_exchange: Multi-currency, FX-adjusted] "
                ":red-badge[:material/shield: VaR / CVaR with out-of-sample check]")
    st.markdown(
        """
**Contents**
1. [Map of the app](#readme-map) — every tab and its sections, as a tree
2. [Catalog — how it works](#readme-download) — downloading one or
   more tickers, what you see, columns, euro-area tickers, CSV import
3. [Adj Close — backward adjustment](#readme-adj-close) — notation, construction,
   returns, data check
4. [Cache — how it works](#readme-cache) — storage, when data is downloaded again,
   the Cache tab (filters, update, download, delete, editing name / type / currency /
   sector)
5. [Watchlists — how it works](#readme-watchlists) — universes, storage,
   what survives a restart
6. [Markowitz optimization — how it works](#readme-markowitz) — the seven
   blocks, returns and currency, estimates, the long-only frontier, checks, caveats
7. [Black-Litterman — how it works](#readme-bl) — the steps, how much a view counts,
   market capitalizations, the model
"""
    )
    st.subheader("Map of the app", anchor="readme-map")
    st.caption("Every tab and its sections, top to bottom. Details in the sections below.")
    st.code(APP_MAP, language=None, wrap_lines=True)   # narrow screens: wrapped
    st.divider()

    st.subheader("Catalog — how it works", anchor="readme-download")
    st.markdown(
        """
**The catalog.** The app knows 294 instruments (`catalog/assets.csv`: ticker,
name, type, index, sector, industry, country, exchange, currency, first date).
The table is filtered on these metadata only: browsing never reads a price
history nor contacts a provider. The filters (Index, Country, Sector,
Currency, Asset class, Cache) are empty by default and independent: within a
filter any of the chosen values (OR), between filters all of them (AND); all
empty = the whole catalog. **Index** holds the market groups S&P 100, DAX 40,
FTSE MIB and FTSE 100, the same filter in Catalog, Cache, Watchlists and
Markowitz: none chosen = no restriction; S&P 100 + DAX 40 + sector Technology =
the technology stocks of the two indices (an instrument in two groups is listed
once). Each value can be removed on its own, or all at once. Filters never download
or compute anything. When the app opens every asset shown is selected, and the
selection follows the filters (DAX 40 = its 40 stocks) until you touch it: tick or
untick a row, or press *Clear selection* or *Select all filtered*. From then on it is
yours, and is kept when the filters change. Before downloading
the tab shows how many are selected, already cached and to download, the
approximate size and the currencies that the cached exchange rates cannot
convert. *Add to my cache* fetches only the missing histories (default 10
years; 1, 3, 5, 20 years or the full history), one request per ticker.

**Downloading data**
- Type one or more Yahoo tickers (e.g. `AAPL`, `ENI.MI`, `^GSPC`) separated by
  commas, spaces or new lines, and/or upload a file: a **CSV with one ticker per row** (with a `Ticker` or
  `Symbol` header, only that column is read, so names and weights may stand next to it) or a text with
  several tickers per row. Both lists are merged, duplicates removed.
  Press **Load**. With one ticker its detail is shown directly; with several, the summary lists the tickers downloaded and those **not downloaded, with the
  reason**: invalid symbol, unknown/delisted ticker, Yahoo rate limit, network
  error, no data since 2002 (euro-area tickers).
- **Also download Adj Close & Dividends** (ticked by default): besides OHLCV it
  downloads *Adj Close* and *Dividends*. Once there, they stay in the cache and
  are kept up to date. Unticked, only the base **OHLCV** data is downloaded/shown.

**What you see**
- Metrics of the last stored session: Open, High, Low, Close, Volume (+ Adj Close) and,
  when a later session has closed, why its price is not there.
- Dividends of the last 12 months and number of payments in the history.
- Chart: **Close** only, or **Close and Adj Close** (2 lines) when ticked.
- Full history table and a **Download CSV** button.

**Columns**
| Column | Meaning |
|---|---|
| Open / High / Low / Close | daily prices, **adjusted for splits only** |
| Volume | traded quantity |
| Adj Close | Close also adjusted for **dividends** (total return) |
| Dividends | dividend paid on the ex-date, 0 on the other days |

Everything downloaded or imported is kept in the **cache** (see the next section),
so loading a ticker again is instant unless new sessions are available.

**Euro-area tickers** (`.MI`, `.PA`, `.DE`, `.AS`, `.MC`, …)
- Their history is requested from Yahoo **from 2002-01-01**: before the euro,
  Yahoo mixes old-currency dividends (e.g. lire) with euro prices, and Adj Close
  would turn negative. A note names the histories that start there for this reason.

**CSV import** (instruments not on Yahoo Finance)

Upload **one or more** files at once. A table lists them: the **Ticker** to save
each one as (proposed from the file name, editable) and whether the file has
**Adj Close** / **Dividends** (pre-ticked when found in the header). After
**Import**, a summary lists the imported files, how each was read (order of the
dates, decimal comma, rows left out) and those that failed, with the reason.

Columns are read **by name first**, so with recognised names the **order does not
matter**. Names are case-insensitive:

| Column | Accepted names |
|---|---|
| Date | `Date`, `Datetime`, `Time`, `Timestamp`, `Data` (otherwise the first column) |
| Close | `Close`, `Price`, `Chiusura`, `Prezzo`, `Ultimo`, `NAV`, `Quota`, `Valore quota` |
| Open / High / Low / Volume | `Open`, `High`, `Low`, `Volume`, or `Apertura`, `Massimo` (`Max`), `Minimo` (`Min`), `Volumi` |
| Adj Close | `Adj Close`, `AdjClose`, `Adj_Close`, `Adj Price`, `Adj_Price`, `Adjusted Close`, `Adjusted_Close`, `Chiusura rettificata` |
| Dividends | `Dividends`, `Dividend`, `Div`, `Dividendi`, `Dividendo` |

- **Format**: columns separated by commas, semicolons, tabs or `|`; dates as
  `2024-01-31`, `31/01/2024`, `01/31/2024` or `31 Jan 2024`; decimal point or
  decimal comma, with or without a separator of the thousands. The order of day and
  month and the decimal mark are read from the whole file. A file that can be read
  in two ways (every day ≤ 12, or only numbers like `1.234`), or that mixes two ways,
  is **refused with the reason**: nothing is guessed.
- Rows without a valid date or price (totals, notes), with a price of zero or less,
  or of a day already in the file are left out and counted in the summary.
- Only the date and **Close** (or `Price`) are required. Missing Open/High/Low are
  set equal to Close, a missing Volume to 0. Columns with other names are ignored.
- **No recognised names** (e.g. a header `A,B,C,...`): the **order** is used
  (Yahoo order) and the number of columns must match the ticked boxes:
  5 → Open, High, Low, Close, Volume · 6 → Open, High, Low, Close, **Adj Close**,
  Volume · 7 → Open, High, Low, Close, Adj Close, Volume, **Dividends**.
- **A single price column**, whatever its name, is treated as Close.
- **Adj Close / Dividends ticks** in the import table: pre-ticked when the header contains
  one of the names above. Ticked but missing → error; unticked → the column is ignored.
- **Mixed headers**: if some columns have recognised names but Close does not
  (e.g. `Date,Close_EUR,Adj Close`), the order is **not** used as a fallback and the
  import fails with *"Could not find a 'Close' column"*: rename that column to `Close`.
- An Excel workbook (`.xlsx`) is not a CSV: save the sheet as CSV first.
"""
    )

    st.subheader("Adj Close — backward adjustment", anchor="readme-adj-close")
    st.markdown(
        "Notation: $P_t$ is the **closing price** (the *Close* column), $D_t$ the "
        "**dividend** paid to the holder of one share at $t$ (the *Dividends* "
        "column), $T$ the **last date** of the sample, and $AP'_t$ the "
        "**backward-adjusted closing price** (the *Adj Close* column). Splits and "
        "other mechanical corporate actions are already applied to both $P_t$ and "
        "$AP'_t$, so the two series differ only in the treatment of dividends."
    )
    st.markdown("**1. Construction.** The series is built backward from $T$, "
                "where it equals the closing price, $AP'_T = P_T$. For "
                "$t = T-1, \\dots, 0$:")
    st.latex(r"\begin{gathered}AP'_t \;=\; P_t \cdot \prod_{\tau=t}^{T}"
             r"\left(1 - \frac{D_{\tau+1}}{P_\tau}\right), \\ D_{T+1} = 0\end{gathered}")
    st.markdown("Each dividend multiplies **all earlier prices** by a factor "
                "$\\left(1 - D_{\\tau+1}/P_\\tau\\right) < 1$, hence")
    st.latex(r"\begin{gathered}AP'_t \;\le\; P_t \quad \forall t, \\ AP'_t = P_t "
             r"\\ \text{after the last dividend date}\end{gathered}")
    st.markdown("**2. Returns.** With $r^P_t = P_t / P_{t-1} - 1$ the linear "
                "return on the closing price, the linear return on the "
                "backward-adjusted price includes the dividend:")
    st.latex(r"\begin{aligned}r^{AP'}_t &= \frac{AP'_t}{AP'_{t-1}} - 1 "
             r"\\ &= \frac{P_t}{P_{t-1} - D_t} - 1 "
             r"\\ &= \frac{P_t - P_{t-1} + D_t}{P_{t-1} - D_t}\end{aligned}")
    st.markdown("which is very close to the return on the **forward-adjusted** "
                "price $AP_t = P_t \\prod_{\\tau=0}^{t}\\left(1 + D_\\tau / P_\\tau\\right)$, "
                "i.e. the closing-price return plus the dividend yield $D_t / P_{t-1}$:")
    st.latex(r"\begin{aligned}r^{AP}_t &= r^P_t + \frac{D_t}{P_{t-1}} "
             r"\\ &= \frac{P_t - P_{t-1} + D_t}{P_{t-1}}\end{aligned}")
    st.markdown(
        r"""
**In practice**
- Today $AP'_T = P_T$; going back in time, Adj Close falls below Close at every dividend.
- **Markowitz** and **Black-Litterman** use Adj Close (total return). With *Use
  Adjusted Close only* (on by default) an asset without Adj Close in the cache is
  reported by name, never replaced by Close; turned off, such an asset uses its Close
  (price only, dividends not included) and is listed in the result notes.
- **Data check**: a dividend worth half the previous close or more
  ($D_{\tau+1} \ge 0.5\,P_\tau$) would make the factor $\le 0.5$ (or negative): it is
  treated as a Yahoo data error, ignored, and Adj Close is rebuilt with the formula
  above (a warning is shown in the ticker view).
"""
    )

    st.divider()
    st.subheader("Cache — how it works", anchor="readme-cache")
    st.markdown(
        """
**Storage**
- Each ticker is one file `cache/<TICKER>.parquet` (the data) plus
  `cache/<TICKER>.json` (metadata: rows, first/last date, currency, last check,
  whether it was imported, data corrections).
- Base columns are OHLCV; *Adj Close* and *Dividends* only when requested (or
  present in an imported file), then always kept up to date.

**When data is downloaded again** (any tab, also the Portfolio)
- **Up to date** (holds the last *completed* session of its exchange) → read from
  disk, no download. Exchange close times are taken into account, and the
  holidays of New York, London, Frankfurt and Milan.
- **Missing sessions** → only those days are downloaded and appended.
- **Yahoo re-adjusted the history** (a split, or a dividend for Adj Close): the
  last 10 stored sessions are compared and, if any changed, the whole history is
  downloaded again; if that download fails or comes back truncated, the last valid
  history is kept (never a mix of two adjustment bases) and retried later.
- **Force refresh** (Catalog tab, next to *Also download Adj Close & Dividends*, off by default) → the whole history of the tickers being loaded is downloaded again.
- **A stored session that Yahoo no longer sends** stays when a history is
  downloaded again (Yahoo sometimes empties a bar it had sent), as long as its
  prices are on the basis of the new ones: not across a split, not on a holiday.
- **Show charts and detailed information after download/import** (Catalog tab,
  off by default; also used by the CSV import) → off, a download or import only
  fetches, checks and saves the histories and shows a compact summary
  (successfully downloaded / imported, already available, failed, total time):
  no chart, table or statistic is built and no history is read again, so batches
  of 100 instruments are about 10× faster. On, the *Last trading day* table and
  each instrument's *Detail* are panels: a history is read and its chart built
  only when its panel is opened. Charts stay available in the Cache tab without
  downloading again.
- **Cache status vs the requested coverage**: an instrument in my cache whose
  stored history is shorter than the coverage chosen (e.g. 1 year stored, 20
  years or Full history requested) is **More history needed** and counts as a
  network request — one download extends it. Coverage follows what was
  requested: a recent IPO downloaded with *Full history* covers any longer
  request and is never asked again; market holidays do not matter. My CSV
  imports are **Imported (private)** and never downloaded. The CSV import does
  not replace an instrument already in my cache unless *Replace* is ticked.
- **Never refreshed**: CSV-imported histories (they are not on Yahoo).
- A file that cannot be read (corrupt) is rebuilt with a fresh download.
- If Yahoo has nothing for a session (an unlisted holiday, or a bar it sends
  empty), the history is *No data yet* and Yahoo is not asked again for an hour.
- **A request that fails** (no network, a service that does not answer) is tried
  three times; then the stored history is used, the reason is shown and the history
  is *Update failed* until its session arrives.

**The Cache tab**
| Column | Meaning |
|---|---|
| Ticker / Name | symbol; name (from Yahoo, editable) |
| Category | *Core* (shipped with the app, protected), *Personal* (a public history you added), *Imported* (your CSV, private) |
| Type / Sector | Stock, ETF, Fund, Index, Currency, Crypto, …; sector for stocks (from Yahoo, editable) |
| Source | *Yahoo* or *CSV import* |
| Currency | trading currency (from Yahoo or the symbol, editable) |
| From / To / Rows | first and last date, number of daily rows |
| Last close | last Close in the cache |
| Adj Close / Dividends | ✓ if those optional columns are stored |
| Stored range | coverage requested when downloading (e.g. 10 years, full, or a custom range) |
| Freshness | *Up to date* · *Update due* (the last session closed less than 12 hours ago: the next update brings it) · *No data yet* (the source was asked and had no price for it) · *Stale* (an update is late, or the source has had nothing for more than two sessions) · *Update failed* (the last update failed) · *Range end* (custom range, not updated after its end) · *Imported* |
| Missing sessions | shown when there are any: sessions of the last 30 days for which the source had no price (Yahoo sometimes sends an empty bar). No value is invented; an update fills them when the source has them |
| Auto update | whether *Update my cache now* includes it |
| Last checked | last time the ticker was checked against Yahoo |

- **Search, sort, filters**: text search, several sort levels, *Show only*
  (Not up to date, No Adj Close, Errors, Imported) and Excel-style column filters;
  **Reset** restores the defaults.
- Tick rows (or *Select all filtered*), then:
  - **Update selected** — missing sessions only; CSV imports are skipped. The
    message says which ones were updated, which were up to date already, which
    have no price yet at the source and which failed, with the reason.
  - **Download full history** / **Extend history** — download the history
    again from an earlier start (never truncates).
  - **Remove from my cache** — the instrument leaves *your* cache; the public
    history is deleted from the server only when no other user has it in theirs;
    your CSV imports are deleted for good, and the dialog names them. Core data cannot
    be removed.
  - **Add to watchlist**, **Enable / Disable auto update**.
  - **Download Close / Adj Close / OHLCV + Adj + Div** — the file is built when
    you press the button: a wide CSV (Date + one column per ticker) or a ZIP with
    one CSV each (OHLCV + Adj + Div: always one CSV each). Adj Close is never
    replaced by Close: tickers without a stored Adj Close are left out and listed.
    A prepared file disappears when the selection, the format or the data change.
  - **Fetch / repair Adj Close** — downloads Adj Close & Dividends from Yahoo
    for the selected histories that lack them; CSV imports are never touched;
    exchange and risk-free rates have no adjusted series (not applicable).
- **My labels: name, type, currency, country, sector and industry** (expander below the table, for the
  rows shown by the filters; save with *Save changes*, or tick *Save
  automatically*, off by default): your values override Yahoo's and are kept when the
  ticker is updated and are private to you; clear a cell to go back to Yahoo's value. Use it e.g. to give
  `^892400-USD-STRD` a name, or to set the currency of an imported fund (needed for
  the currency conversion). Only labels: the ticker does not change, so the history
  keeps updating from Yahoo. **My index groups**: your own memberships (shipped
  indices or your groups, created in *Manage my index groups* with an optional
  CAPM benchmark); shown as "(mine)" in the Index column and filter; official
  membership (*Index (official)*) cannot be removed. Private, in the backup.
- Name, type, currency and sector are downloaded from Yahoo with the history
  (sector and industry for stocks); **Update** downloads them again. Labels are
  set after loading, never before: in the Catalog tab below the summary of a
  download or of a CSV import, and here at any time.
- **Clear my cache** removes every personal and imported history from your
  cache (asks for confirmation); core data are kept.
- A note names the euro-area histories that start on 2002-01-01 because of the euro.
"""
    )

    st.divider()
    st.subheader("Watchlists — how it works", anchor="readme-watchlists")
    st.markdown(
        """
A **watchlist** is a named list of instruments (an id, a name, the tickers,
created and modified dates): references only, never prices, so it may list
instruments not downloaded yet. Select one (or create a new one), tick its
assets in the catalog table (the *Cache* column says which ones you have),
then **Save**, **Rename**, **Delete**, **Download missing data**
(only the missing ones, 10 years) or **Open in Markowitz** (the missing
ones are listed there, to download or leave out). *Add to watchlist* in the
Catalog and Cache tabs adds the selected rows. A **saved portfolio** is
different: the result of an optimisation (*Saved portfolios* tab).

**Who sees what.** Shared and public (one copy for every user): the catalog,
the core data in `seed/` and the public histories downloaded from Yahoo
Finance, the ECB or the Bank of England in `cache/` — if two users download
AAPL there is one file. Private, one folder per user in `users/` (never
published: ignored by git): which histories are in *my* cache, my labels,
automatic-update preferences, CSV imports, watchlists, saved portfolios and the
outcome of my *Update* runs. A signed-in viewer has a folder named by a hash
of the e-mail (the e-mail is not stored); an anonymous visitor gets a random
folder for the browser session only (kept for an hour if the connection is lost),
deleted 3 days after its last change.

**Streamlit Community Cloud.** Its file system is not persistent: a restart or
a redeploy empties `cache/` and `users/`. Keep your work with **Workspace
Backup & Restore** (Cache tab): a JSON configuration (cache list, labels,
preferences, watchlists, saved portfolios, Markowitz settings) or a ZIP that
also holds your CSV imports; public prices are not included. Restoring shows
what is available on the server and what must be downloaded, and downloads
nothing by itself. A restore is one transaction: the whole backup is checked
first (structure, types, names, tickers, dates, currencies, finite numbers in
the ranges of the inputs, weight limits, imported histories; in a ZIP no
unexpected, linked, duplicated or encrypted file) and refused as a whole if
anything is invalid; then your private folder is copied aside, written, and put
back as it was if anything fails (also after a crash, at the next start). With
*Replace* off nothing existing is overwritten or deleted: a name already in use
(ignoring upper/lower case) is restored as "name (restored)", "name (restored
2)"… (portfolios "name (2)"…), and your cache preferences and CSV imports are
kept. With *Replace* on, the item with the same name is replaced. The daily GitHub Actions update (after 18:15 and 22:45 Rome) covers the core
data in `seed/`; the histories you added are updated by the *Update* buttons —
or, on a computer where `users/` persists, by `python tools/update_cache.py`.
For a single-user local install set `OHLCV_USER_SPACE` (e.g. `local`) so your
data stay in one folder across sessions. No paid storage is used.
"""
    )
    st.subheader("Markowitz optimization — how it works", anchor="readme-markowitz")
    st.markdown("""**Expected returns estimation.** Historical arithmetic mean remains the default.
CAPM and Hybrid Historical–CAPM change only the expected-return vector. Covariance estimation is independently selectable, in Markowitz and Black–Litterman (historical sample, Ledoit–Wolf shrinkage, or the index model with a global or local indices), and so is the return frequency of Σ (daily ×252 or weekly ×52; Automatic = weekly when the assets close at different times).
Global benchmark (default ACWI, the iShares MSCI ACWI ETF in USD) or local benchmarks, each an ETF on the home market of its index in local currency (OEF for the S&P 100 in USD, EXS1.DE for the DAX and MIBA.MI for the FTSE MIB in EUR, CUKX.L for the FTSE 100 in GBp), may be selected and customised. In Local mode each asset takes, in order: its manual override; itself if it is a configured benchmark (e.g. MIBA.MI: beta = 1); the benchmark of its index groups (shipped or yours; different benchmarks need a choice); otherwise a benchmark must be entered. A table shows each asset's benchmark and how it was assigned. CAPM betas use adjusted prices converted to the analysis currency before matching price endpoints; the beta period and frequency are independently configurable. Betas are slopes of excess returns over the risk-free rate of each period. A manual annual arithmetic market premium is an assumption; historical premiums are estimated per benchmark from its own daily sample as mean(R_m − r_f) ×252, with r_f the rate of the same dates (the chosen rate series), not today's rate; the CAPM line starts at today's r_f. Local premiums are in the same analysis currency and represent a multi-market heuristic. The hybrid combines the historical and CAPM estimates. No benchmark download is automatic; explicit fetch only. Model estimates are not guaranteed forecasts.""")
    st.latex(r"\beta_i=\frac{\operatorname{Cov}(r_i-r_f,\,r_m-r_f)}{\operatorname{Var}(r_m-r_f)},\quad ERP_m=252\,\overline{(r_{m,t}-r_{f,t})},\quad \mu_i^{CAPM}=r_f+\beta_i ERP_m")
    st.latex(r"\mu_i^{hybrid}=(1-\alpha)\mu_i^{hist}+\alpha\mu_i^{CAPM}")
    st.markdown("**Covariance estimators.** *Ledoit–Wolf* estimates the covariance with denominator T, then shrinks it toward a scaled identity with an intensity δ estimated from the data (Ledoit & Wolf, 2004). "
                "The *index model* (Sharpe 1963; Benninga & Mofkadi, Financial Modeling, §12.5) regresses each asset on a market index and keeps the sample variances: "
                "*global* uses one index for every asset (MSCI ACWI, ACWI), *local* the index of each asset's market (the same benchmarks as the local CAPM; an asset outside every group uses the global index), "
                "so that two assets of different markets covary through their indices. Index prices are converted to the analysis currency and paired with the assets on the same dates. "
                "Adjusted beta shrinks the raw CAPM beta toward one; the target weight defaults to one third when enabled. All are off by default. See [COVARIANCE.md](https://github.com/Cg4Vg8/Portfolio-Builder/blob/main/docs/COVARIANCE.md) for assumptions and references.")
    st.latex(r"S=Y^\top Y/T,\quad \Sigma_{LW}=k[(1-\delta)S+\delta\,\tfrac{\operatorname{tr}S}{n}I],\quad k=252\text{ or }52")
    st.latex(r"\sigma_{ij}^{\text{index}}=\beta_i\beta_j\operatorname{Cov}(r_{m(i)},r_{m(j)})\ (i\ne j),\quad \sigma_{ii}^{\text{index}}=s_i^2,\quad \beta_i=\frac{\operatorname{Cov}(r_i,r_{m(i)})}{\operatorname{Var}(r_{m(i)})}")
    st.latex(r"\beta_{used}=(1-\gamma)\beta_{raw}+\gamma")
    st.caption("Example: arithmetic risk-free rate 3%, market premium 6%, beta 1.2 → CAPM 10.2%. With historical mean 14% and CAPM weight 50%, hybrid return 12.1%. See [CAPM.md](https://github.com/Cg4Vg8/Portfolio-Builder/blob/main/docs/CAPM.md) for details, assumptions and sources.")
    st.markdown(
        r"""
**The question.** Given the assets you choose, which fully invested, long-only
portfolio has the lowest estimated risk, and how much more risk must you accept
for a higher estimated return?

**One page, seven blocks**
1. **Data** — start and end date (default: the last 5 years), the
   **Investment Universe** (empty by default; the cached assets in a filterable
   table: tick them, or filter by market groups and *Select all filtered*, or
   take a watchlist or a saved portfolio —
   instruments not in your cache are listed, to download or leave out; filters only
   change what is shown, never the selection nor the result; each selected asset
   is *eligible* or *excluded* with the reason — incompatible analysis period,
   insufficient historical data, missing FX conversion, unknown currency — and
   only the eligible ones are optimised; nothing is excluded for its returns),
   analysis currency (default
   EUR), **risk-free rate** — a list of the rate series in the cache (name,
   currency, latest value up to the end date, its date): the series of the
   analysis currency is chosen by default and again whenever the currency
   changes (€STR for EUR, ^IRX for USD, SONIA for GBP); you can pick another one (a warning
   says when its currency differs from the analysis currency) or *Custom
   Risk-Free Rate* (annual effective, finite and above −100%, as the
   conversion ((1 + r)^(1/252) − 1) × 252 requires). A series without a valid
   value on or before the end date is not available and never the default.
   If the currency has no series nothing is chosen silently:
   pick one, and *Calculate* stays disabled until you do. Choosing reads only
   the cache; a series older than a week is refreshed when you press
   *Calculate*. The series and the value used are saved with the portfolio — and
   **Calculate frontier**, which estimates the parameters and computes the whole
   frontier and the optimal portfolio in one step. If the data cannot be used,
   the asset and the problem are shown right there.
2. **Data and method** (collapsible) — effective period and number of common
   returns, estimated return and volatility of each asset, annualised covariance
   matrix, formulas and assumptions.
3. **Efficient frontier** — risk–return chart (x = estimated annual volatility,
   y = estimated annual return, both in %): the single assets (name on hover),
   the efficient branch, $r_f$ and the **capital market line**, the global
   minimum-variance portfolio, the **optimal (maximum Sharpe ratio)** portfolio
   and the selected one. Beside the chart, two bars move the selected portfolio **along the
   capital market line** — **target annual return** and **target annual
   volatility** — and next to each a box takes an exact value (4 decimals); the
   four stay in step, and the point for a typed value is exact. They start at the
   optimal portfolio (*Optimal portfolio (max Sharpe)* goes back to it);
   to its left part of the capital is lent at $r_f$, to its right it is borrowed
   at $r_f$. An asset with an estimated
   volatility below 1% (e.g. a money-market ETF) is flagged: it behaves almost
   like a risk-free asset, so the low end of the frontier looks like a straight
   line from it rather than a curve.
4. **Selected portfolio** — beside the chart: estimated annual return, volatility and Sharpe
   ratio; under it, the **allocation**: table of the assets held (zero weights are not listed) and of the
   part at $r_f$, largest first, with the total: weight, amount for the capital
   (default 10,000 in the analysis currency), end-date price, shares (whole by
   default) and the actual amounts and weights they give; download it as CSV.
5. **Portfolio analytics** (collapsible, built when opened) — share of the risk of
   each asset, correlation map of the covariance used, growth and drawdown over
   the sample next to an equal-weight portfolio.
6. **VaR and CVaR** — of the selected portfolio, on the daily
   returns of the sample: historical simulation or parametric normal,
   confidence 90 / 95 / 99%, horizon in days (overlapping h-day returns or
   1-day × √h), in % and as an amount of the capital, with the loss
   distribution. VaR = loss not exceeded at that confidence; CVaR = average
   loss beyond it (both positive fractions of the capital, CVaR ≥ VaR). The
   portfolio is rebalanced daily; a day losing 100% or more ends an h-day
   window there (insolvency: the window's return is the loss to that day, later
   days are not compounded), so such losses are never dropped. A loss above
   100% (short positions, leverage) means negative net worth — a residual
   obligation beyond the capital — and is flagged; an infinite return stops the
   calculation with a message. The daily returns are those of the Adjusted Close prices
   (dividends already included, never added again), plus the part at $r_f$,
   minus the short borrow cost (cost / 252 a day on the short notional).
7. **Save portfolio** — stores the selected portfolio in *Saved portfolios*. A name
   already in use is refused and the saved portfolio is kept as it is.

Changing assets, period, currency, weight limits or risk-free rate discards
the frontier (press *Calculate frontier* again); so does any change of the
cached data it was computed from — prices (also corrections of past values),
exchange rates, the risk-free series, an asset's currency — detected from the
files' modification time and size only, without reading the histories again.
Moving the target only picks a point already computed.
"""
    )
    st.markdown("**Formulas and assumptions** (summary; details below)")
    st.markdown("The expected return of each asset is **estimated** from the historical "
                "(arithmetic) mean of its daily returns: an estimate from the past, not a "
                "forecast. Variance and volatility are estimated from the same returns; "
                "volatility is the square root of the variance.")
    st.latex(r"r_{i,t} = \frac{P_{i,t}}{P_{i,t-1}} - 1")
    st.latex(r"\mu_i = 252\cdot\frac{1}{T}\sum_{t=1}^{T} r_{i,t}")
    st.latex(r"\begin{gathered}\Sigma_{ij} = 252\cdot\frac{1}{T-1}\sum_{t=1}^{T}"
             r"\\ (r_{i,t}-\bar r_i)(r_{j,t}-\bar r_j)\end{gathered}")
    st.latex(r"\begin{gathered}\mu_p = w^\top\mu \qquad \sigma_p^2 = w^\top\Sigma w "
             r"\\ \sigma_p = \sqrt{w^\top\Sigma w}\end{gathered}")
    st.latex(r"SR_p = \frac{\mu_p - r_f}{\sigma_p}")
    st.latex(r"\begin{gathered}\text{GMV:}\quad \min_w\ w^\top\Sigma w "
             r"\\ \text{s.t.}\quad \sum_i w_i = 1,\ w_i \ge 0\end{gathered}")
    st.latex(r"\begin{gathered}\text{Target } m:\quad \text{the same and} "
             r"\\ w^\top\mu = m, \\ m \in [\mu_{GMV},\ \max_i \mu_i]\end{gathered}")
    st.latex(r"\begin{gathered}\text{Max Sharpe:}\quad "
             r"\max_w \frac{w^\top\mu - r_f}{\sqrt{w^\top\Sigma w}}"
             r"\\ \text{s.t.}\quad \sum_i w_i = 1,\ w_i \ge 0\end{gathered}")
    st.latex(r"\begin{gathered}\iff\quad \min_y\ y^\top\Sigma y "
             r"\\ \text{s.t.}\quad (\mu - r_f 1)^\top y = 1,\ y \ge 0, "
             r"\\ w = \frac{y}{1^\top y}\end{gathered}")
    st.latex(r"\begin{gathered}\text{Capital market line:} \\ "
             r"\mu = r_f + SR^{*}\,\sigma\end{gathered}")
    st.latex(r"\begin{gathered}\text{On it:}\quad w = \alpha\,w^{*}, \\ "
             r"\text{cash} = 1 - \alpha, \\ "
             r"\mu_p = r_f + \alpha\,(\mu^{*} - r_f), \\ \sigma_p = \alpha\,\sigma^{*}"
             r"\end{gathered}")
    st.markdown(
        """
- **Selected portfolio**: it moves along the capital market line — α in the
  max-Sharpe portfolio w* and 1 − α at r_f: lending for α < 1, borrowing at r_f
  for α > 1, up to the highest estimated return of the assets. Without a
  max-Sharpe portfolio it moves along the efficient frontier instead.
- **Prices**: Adjusted Close (total return) from the local cache, converted to the
  analysis currency with the exchange rate of each date (latest past value, at most
  7 days old; a rate that is zero, negative, infinite or not a number is never
  used, and a date without a valid rate has no price — never 1, never a later
  rate); only the dates on which every asset has a price are used, so every
  return compares the same two dates for all assets. Nothing is filled; Close replaces
  a missing Adjusted Close only when *Use Adjusted Close only* is turned off. *Data and method* reports the sampling: aligned dates, returns,
  returns per year, intervals of 1 / 2 / 3+ business days and the weekdays
  without a common price, with a warning when the sample is irregular (the
  annualisation ×252 assumes one return per trading day).
- **Frontier**: 51 points from the global minimum-variance portfolio to the highest
  estimated return, plus the max-Sharpe portfolio; the last point is the
  minimum-variance combination of the assets sharing max μ.
- **Max Sharpe**: exists only if some asset has an estimated return above r_f; it is
  solved exactly through the convex problem in y above.
- **Checks on every point**: finite weights, |Σw − 1| ≤ 1e-9, wᵢ ≥ −1e-12,
  |wᵀμ − m| ≤ 1e-9; return and volatility recomputed from the weights. Σ is used as
  estimated, never modified.
- **Not modelled**: short selling, transaction costs, other constraints. The capital
  market line assumes lending and borrowing at r_f. μ and Σ are noisy estimates: the
  frontier describes the past sample.
"""
    )
    st.markdown("**Returns.** Adjusted Close prices $P_{i,t}$ (total return) from the local "
                "cache are converted into the analysis currency and aligned on the dates on "
                "which **every** asset has a price, so each return compares the same two dates "
                "for all assets. Nothing is filled, and Close is used in place of a missing "
                "Adjusted Close only when *Use Adjusted Close only* is turned off:")
    st.latex(r"r_{i,t} = \frac{P_{i,t}}{P_{i,t-1}} - 1")
    st.markdown(r"**Currency conversion.** A price in currency $c$ is converted with the "
                r"daily rate $X_t$ (units of the analysis currency per 1 $c$, Yahoo symbol "
                r"`cBASE=X`, e.g. `USDEUR=X`; else the inverse or a cross through USD or GBP), taken "
                r"from the cache as of each date (latest past value, at most 7 days old), so "
                r"the return includes the exchange-rate return:")
    st.latex(r"\begin{gathered}P^{base}_{i,t} = P_{i,t}\,X_t \\ \Downarrow \\ "
             r"1 + r^{base}_{i,t} = (1 + r_{i,t})(1 + r^{X}_{t})\end{gathered}")
    st.markdown("An asset with an unknown currency or without the exchange rate in the cache "
                "stops the calculation, with the symbol to download.")
    st.markdown(r"**Estimates.** With the $T \times n$ panel $R$ of daily returns, "
                r"annualised once (×252), as decimals (Σ from weekly returns: the same "
                r"formula on the returns between the last common prices of consecutive weeks, "
                r"×52 — see *Covariance returns* below):")
    st.latex(r"\begin{gathered}\mu = 252\cdot\frac{R^\top 1_T}{T}, \\ "
             r"\Sigma = 252\cdot\frac{Y^\top Y}{T-1}, \\ Y = R - 1_T\,\bar r^\top"
             r"\end{gathered}")
    st.markdown("With the default estimator, the expected return $\\mu_i$ is **estimated** from the historical mean of "
                "daily returns — an estimate from the past, not a forecast. CAPM and Hybrid replace the expected-return vector. Optionally select Ledoit–Wolf or an index-model covariance independently. For weights $w$:")
    st.latex(r"\begin{gathered}\mu_p = w^\top\mu \quad\text{(estimated return)}, \\ "
             r"\sigma_p^2 = w^\top\Sigma w \quad\text{(variance)}, \\ "
             r"\sigma_p = \sqrt{w^\top\Sigma w} \quad\text{(volatility)}\end{gathered}")
    st.markdown("**The frontier.** First the global minimum-variance portfolio (GMV); then, "
                r"for targets $m$ from $\mu_{GMV}$ to $\max_i \mu_i$ (the highest return a "
                "long-only, fully invested portfolio can reach):")
    st.latex(r"\begin{gathered}\min_w\ w^\top\Sigma w \\ "
             r"\text{s.t.}\quad \sum_i w_i = 1,\quad w_i \ge 0 \\ "
             r"\text{and, for a target, }\ w^\top\mu = m\end{gathered}")
    st.markdown(r"**The optimal portfolio.** With the risk-free rate $r_f$ (converted to "
                r"the scale of $\mu$: $((1 + r_{eff})^{1/252} - 1)\times 252$) the optimal "
                "portfolio maximises the Sharpe ratio. It is computed exactly through an "
                "equivalent convex problem, and the capital market line joins $r_f$ to it:")
    st.latex(r"\begin{gathered}\max_w \frac{w^\top\mu - r_f}{\sqrt{w^\top\Sigma w}} \\ "
             r"\text{s.t.}\ \sum_i w_i = 1,\ w_i \ge 0 \\ "
             r"\iff \min_y\ y^\top\Sigma y \\ \text{s.t.}\ "
             r"(\mu - r_f 1)^\top y = 1,\ y \ge 0, \\ w = \frac{y}{1^\top y}\end{gathered}")
    st.latex(r"\begin{gathered}\mu = r_f + SR^{*}\,\sigma \\ SR^{*} = "
             r"\frac{\mu_{p^*} - r_f}{\sigma_{p^*}}\end{gathered}")
    st.markdown("It exists only when some asset has an estimated return above $r_f$; "
                "otherwise the page says so and shows the frontier alone.")
    st.markdown(
        r"""
Only the efficient branch (targets above the GMV return) is drawn. With the
long-only constraint the assets held change along the frontier, so every point
is solved as its own constrained problem (51 points). At the top end, if several
assets share the highest return, the point is their minimum-variance combination.

**The critical line.** Without a gross limit or a borrow cost (long-only, or
any per-asset limits lo ≤ w ≤ hi, short positions included) the whole frontier
is computed exactly by Markowitz's critical line algorithm (critical_line.py): from the
GMV the solution of min ½wᵀΣw − λμᵀw is followed as λ grows; between two
"corner portfolios" the weights are linear in the target return, so every grid
point, every typed target return or volatility (a quadratic) and the max-Sharpe
portfolio (closed form on each segment) are exact interpolations, certified by
the KKT conditions at both ends of each segment. If the path cannot be
certified (e.g. Σ singular on the assets held), the point-by-point solvers
below are used instead.

**Covariance returns.** Markets close at different times (New York 22:00 CET,
Europe 17:30 CET): daily close-to-close returns of a US and a European asset
cover different 24-hour windows, so their daily covariance is biased towards
zero and the optimizer sees diversification that is not there (AAPL and an
S&P 500 ETF listed in Frankfurt: daily correlation 0.32, weekly 0.59). With
*Automatic*, Σ uses weekly returns (×52) when the assets close at different
times and there is at least a year of weekly returns; μ always uses daily
returns (a mean is not biased by asynchronous closes, and r_f is on that scale).

**Checks.** Point by point, each point is solved with SciPy SLSQP or, along the
frontier, from the assets held at the previous point, and polished by solving the
optimality (KKT) conditions exactly (this long-only engine is the fallback of the
critical line whenever no weight limits are set); it is accepted only if the weights are finite, sum to 1
within $10^{-9}$, are $\ge 0$ and meet the target within $10^{-9}$. Return and
volatility are recomputed from the weights. A point that fails is reported and
the line is interrupted there. If all assets have the same estimated return the
frontier is the GMV alone (the selector has a single value). Perfectly
correlated or identical assets make $\Sigma$ singular: it is not modified, and
the weights are flagged as one of several equivalent solutions.

**Caveats**
- $\mu$ and $\Sigma$ are noisy estimates from the sample: the frontier describes
  the past, not the future, and the weights of high-return points are usually
  concentrated in few assets.
- Without weight limits no short selling, costs or other constraints are
  modelled; the capital market line assumes lending and borrowing at $r_f$.
- Euro-area histories start in 2002, so does the common sample if one is included.

**Saved portfolios.** The *Saved portfolios* tab shows the **original saved
results**, never changed by later price updates; *Recalculate using current
data* opens this tab with the same settings and computes the frontier again —
the numbers can differ if prices were updated or corrected. Portfolios can be
exported and imported as versioned JSON; files saved by earlier versions stay
readable. Each portfolio is stored under a random id, never under its name, so
any name works (accents, symbols, "index", names differing only in case); a
portfolio that an earlier version saved over its index file is recovered.

**Data storage and speed.** Three layers. The **catalog**
(`catalog/assets.csv`, metadata only: ticker, name, type, index, sector,
industry, country, exchange, currency, first date) lists the 294 known
instruments — the market groups S&P 100, DAX 40, FTSE MIB and FTSE 100 (all 100
constituents) and the core series — and is browsed, filtered and
selected in the **Catalog** tab without reading any history. The **core data**
are 13 series: the exchange rates EURUSD, GBPUSD, GBPEUR, GBPCHF, GBPJPY
(inverses and crosses through USD or GBP are derived), the risk-free rates €STR, ^IRX,
SONIA and the five beta benchmark ETFs (returns on Adjusted Close) ACWI, OEF, EXS1.DE,
MIBA.MI, CUKX.L, read in place from the read-only
`seed/` folder. No individual stock is shipped: select stocks in the Catalog and press *Add to
my cache* (an index level such as ^FTSE: *Add custom ticker*; default 10
years; 1, 3, 5, 20 years, the full history or a custom date range; an earlier
start re-downloads the history from that date so Adjusted Close stays on one
adjustment basis, a later one never truncates it; a history already on the
server is added without any download). Parquet files use lossless ZSTD level 3
(29% smaller than Snappy, same read speed, Float64 kept). Public histories you
download go to the shared `cache/` (one copy for every user); your CSV imports
and labels stay in your private folder. Core data cannot be removed. Opening
the app reads nothing from the network and only the open tab runs; the risk-free series is updated, if older than a week, when you press
*Calculate frontier*. Long price charts are thinned for drawing only: tables and
every calculation use all the data.

**Weight limits and short selling.** Off by default (every weight between 0% and
100%: the long-only frontier above, unchanged). *Enable individual asset
constraints* sets a global minimum and maximum weight and per-asset exceptions;
*Allow short selling* allows negative weights (default minimum −20%, maximum
100%) with a maximum gross exposure Σ|w| (default 150%) and an optional short
borrow cost. Every portfolio (minimum variance, frontier targets, max Sharpe)
then satisfies Σw = 1, w_min ≤ w ≤ w_max and Σ|w| ≤ L; the limits apply to the
risky portfolio. The gross limit is made convex by writing w = u − v with
u, v ≥ 0 and Σ(u + v) ≤ L, and the borrow cost c is charged on the short side
(return μᵀw − c·Σv); the max-Sharpe portfolio uses the homogeneous transform
y = κw (κ ≥ 0), with no artificial bounds. Every problem is a convex QP solved
by Clarabel (interior point; SciPy SLSQP as fallback; the matrices are built once
per frontier and the multipliers are Clarabel's duals) and a point is accepted
only with a KKT certificate: feasibility within 10⁻⁸, stationarity within 10⁻⁶
(relative) with non-negative multipliers on the active limits, complementarity.
With weight limits the capital market line stops at the optimal portfolio when
a gross limit is set (no borrowing at $r_f$ beyond 100%), otherwise at the
highest certified point. Without short selling minimums below 0% are ignored
and no weight is negative. Limits that no portfolio can meet (e.g. Σw_min > 1,
or a gross limit below the smallest possible Σ|w|) are reported before any
calculation. Limits, short selling, gross limit, borrow cost and per-asset
exceptions are saved with the portfolio and restored by *Load*. Short positions
are theoretical: share quantities are computed only for long-only portfolios;
long, short, net and gross exposures are shown.

**Daily market-data update.** Twice a day (weekends included), after 18:15 and
22:45 Europe/Rome — the European and the New York close — a GitHub Actions job (`.github/workflows/update-data.yml`) brings
the shipped histories, every other history stored in `seed/` and the public
symbols listed in `seed/extra_tickers.txt` (never portfolios or personal data)
up to the last completed session of each market — a history already up to date
(e.g. on a weekend or holiday) is not requested and no observation is created —
incremental, with retries and backoff, today's incomplete session never stored
— and commits `seed/` and its status file. GitHub starts scheduled jobs when it has
room: in December 2026 about one trigger every three hours was served, so the data of
the evening can arrive in the night. The job is therefore triggered every 15 minutes
all day and works only on the first trigger at or after each slot in Rome (CEST or CET)
without a completed run since that slot; a failed run is retried after an hour. Until
the job has run, a core series is *Update due* for 12 hours, then *Stale*. Each history ends as
*updated*, *up to date*, *market closed*, *awaiting publication* (the source has no price
for the last session yet), *stale* or *failed* (old data kept); the run is *ok*, *partial* or
*failed*. The **Cache**
tab shows the last successful update, the last attempt, the next one and these
counts (in a collapsible panel built only when opened), and has an *Update
market data now* button, which also updates the instruments you added (CSV
imports are left as they are). A `seed/` history wins over the local copy in
`cache/` when it ends later or, with the same last date, when its data differ
and were saved later (a correction); an imported copy always stays, and your
names and notes are kept.

**UK market, GBP and pence.** The FTSE 100 group (`indices.FTSE100`) is
all 100 constituents after the 1 October 2026 changes. The quarterly review
announced 2 December takes effect 21 December 2026. London prices and dividends are mostly quoted in pence
(GBp, 1 GBP = 100 GBp): they are divided by 100 once, when converted (returns,
amounts and share quantities in GBP or any other currency); Compass and IHG are
quoted in USD. Inverse pairs (EURGBP = 1 / GBPEUR) and crosses through USD or GBP
(EURCHF = EURGBP × GBPCHF) are derived, never stored. A daily price change of 20× or more is reported as a
probable unit error of the source instead of being used. SONIA comes from the
Bank of England database (series IUDSOIA, overnight, act/365: effective
(1 + r/365)^365 − 1); its database lags a few business days. A session's bar is stored only
after its exchange closed (Europe and London: 18:00 Rome): an incomplete bar is never stored.

**Solver performance** (5 years of daily data, 52 frontier points, this
machine; Clarabel time / KKT certificate time, all points certified, no SLSQP
fallback): caps 0–10% — 10 assets 0.12 / 0.20 s, 50: 0.08 / 0.02 s,
100: 0.33 / 0.10 s, 180: 1.7 / 0.4 s; short −20%/100% with gross 150% and 1%
borrow cost — 10: 0.03 / 0.01 s, 50: 0.32 / 0.04 s, 100: 2.0 / 0.2 s,
180: 5.9 / 1.0 s.
"""
    )

    st.divider()
    st.subheader("Black-Litterman — how it works", anchor="readme-bl")
    st.markdown(_doc("BLACK_LITTERMAN.md"))
    st.latex(r"\Pi=\delta\Sigma w_{mkt},\quad \mu_0=\Pi+r_f\mathbf{1}")
    st.latex(r"\mu_{BL}=\mu_0+CP^T(PCP^T+\Omega)^{-1}(Q-P\Pi)")
    st.latex(r"C=\tau\Sigma,\quad \Omega=\mathrm{diag}(s_1^2,\ldots,s_k^2)")
