# Changelog

## 2026-12-24 — A README for visitors, guides in `docs/`

- The README says in one page what the app does, how to start it and how its numbers are
  checked, with pictures of the current version. What each page does is in
  `docs/FEATURES.md`.
- The guides are in `docs/`, the measurements in a page of their own
  (`docs/PERFORMANCE.md`). The map of the modules follows the code, and a test checks
  every link of the documents.
- **FTSE 100** after the December 2026 review, effective from 21 December: Airtel Mobile
  Commerce (AMC.L) in, IG Group (IGG.L) out. Watchlists and portfolios with IGG.L keep
  working: it is a ticker like any other outside the catalog.
- **Formulas in the guides**: GitHub took their asterisks for italics and dropped the signs.
  The reference to Black and Litterman (1992) is its DOI: the old link had an expired certificate.
- A new version of a guide shows in the README tab at once: it used to wait for the code to change.
- **The modules are in three folders**: `app/` (pages), `engine/` (calculations) and `data/`
  (market data and private storage). The main folder goes from 55 entries to 22. The app does not
  change, and the private data stay where they were.

## 2026-12-23 — A clearer page, and a Catalog five times faster

- **Faster**: with every asset selected, each click in the Catalog read again from the
  disk the data of every shared history. They are now remembered until a file
  changes or a trading session falls due. Same computer, both versions one after the
  other, 8 assets in the cache and 273 shared histories: a click in the Catalog 395 →
  86 ms, opening it again 479 → 87, opening the Cache 423 → 315, a rerun of
  Black-Litterman 84 → 68. The other tabs: no difference beyond the spread.
- **The page uses the width of the screen** (up to 1320 px), with a shorter header and
  seven short tab names that fit on one line. Titles have three clear sizes, long texts
  a readable width, and one style of icons replaces the emoji.
- **Markowitz**: the selected portfolio is beside the frontier, with its figures and the
  two targets, so the chart moves under your eyes; the zoom is in a button under the
  chart; *Allocation* has its own section; VaR figures and chart are side by side.
- **Charts follow the dark theme**: they were white boxes on a dark page.
- The estimates, the portfolios and the saved files do not change.

## 2026-12-23 — A new version no longer needs a restart

- A version published while no page was connected stayed on the server unused: Streamlit
  kept the old modules in memory until a restart, which can delete private data. The app
  now notices that its files changed and reloads them at the next run (`code_refresh.py`).

## 2026-12-23 — Catalog selected at the start, same coverage in both optimizations

- **Catalog**: when the app opens every asset shown is selected, as with *Select all
  filtered*. The selection follows the filters (DAX 40: its 40 stocks) until a row is
  ticked or a button of the selection pressed; then it is kept, as before.
- **Black-Litterman** starts with the coverage of Markowitz: the last 5 years (they were
  10) and, in the table, the assets with at least 5 years of history. Saved portfolios
  keep their own dates.

## 2026-12-23 — Black-Litterman: simpler, and it says what your views do

- **One button instead of two.** After *Calculate market-implied returns* the portfolio
  is there, and follows the views and the limits as they are typed. On the server a
  changed view takes 128 ms instead of 190 with 8 assets, about 350 instead of 480
  with 40; a plain rerun 6 to 8 ms more, for the new chart.
- **What your views change**: each view by name, with the market-implied return, yours,
  the result and its *strength*, how far it moves the return towards yours. The views
  were numbered 1, 2, 3 in a closed section, and nothing said how much an uncertainty of
  3 points counts.
- **One table of results**, from the largest change: returns and weights of the market
  against yours, with a chart of the weights. No more "-0.00%". The app says that
  without views the portfolio is the market, and that no view changes the
  minimum-variance weights.
- δ, τ and the covariance are in *Model settings*, closed, with the same defaults. The
  estimates and the saved portfolios do not change.
- README: how to use the app in four steps, here and in its tab; the guide of
  Black-Litterman has a worked example, and its links work inside the app.

## 2026-12-23 — The app used page by page in a browser: what it found

- **Is a history up to date?** Core series were marked *Stale* as soon as a session
  closed, before any update could bring it, and SONIA from midnight to the evening of
  every working day. *Stale* now means that an update is late: before that a history
  is *Update due* (the session closed less than 12 hours ago) or *No data yet* (the
  source was asked and had no price). When Yahoo sends a day with no values, which
  was lost without a word, the day is listed under *Missing sessions*. The view of one
  title says why it ends before the last session, and *Last update* is on the same
  clock as *Last checked* (it was in UTC).
- **No session lost in a new download.** Yahoo sometimes withdraws prices it had sent
  (on 23 December the last sessions of the Milan, Frankfurt and London ETFs): *Force
  refresh*, *Download full history* and the re-download after a dividend replaced the
  whole history and lost them. They now stay, on the basis of the new prices.
- **A failed request is not a missing price.** Without an answer from the source (network,
  service down) a history with stored prices was shown as updated: the request was not
  repeated and the title was not asked again for an hour. It is now tried three times,
  then *Update failed* with the reason, also for the rate of *Calculate frontier* and
  the benchmarks of the CAPM. The message of *Update selected* separates the histories
  updated, up to date already, without a price yet and failed.
- The scheduled update is triggered every 15 minutes, all day: GitHub served about
  one trigger every three hours, and the data of the evening arrived in the night or
  not at all. A failed run is repeated after an hour. The texts no longer promise an
  exact time.
- **Watchlists** keep their assets outside the catalog and my cache: saving a list
  deleted them. The assets of the list come first, and an imported list always finds
  a free name.
- **CSV import**: Italian dates were read with day and month exchanged (03/04 as
  4 March) and prices of zero or less were accepted, without a word. The order of the
  dates and the decimal mark are now read from the whole file: semicolons, tabs,
  decimal commas and Italian column names are accepted, a file that can be read in
  two ways is refused with the reason, and the rows left out are counted.
- **Analyses in CHF and JPY** left out every euro and dollar asset: their rates are
  now derived through GBP from the core series. Against Yahoo's direct rates the median
  difference is 0.006% (EURCHF) and 0.010% (USDJPY).
- **Saved portfolios**: *Save* in the Markowitz tab replaced a portfolio with the same
  name; the name is now refused and the saved one stays. The file with all portfolios
  is never an old one, the list starts from the latest, and the import sections stay
  open with their result. A file just imported leaves the uploader: a second press of
  *Import* added a copy. Each portfolio says how its expected returns were estimated
  (historical mean, CAPM or hybrid): only the covariance was named.
- **A saved portfolio opened again** says only what is true: next to the frontier just
  recalculated the page said that it was discarded and to press *Calculate frontier*,
  and "loaded from the saved analysis" stayed over other settings. With an asset missing
  from the cache the frontier waits for it, then comes back with the saved point (it was
  lost). In Black-Litterman the missing assets have their download button, and those
  downloaded from the Catalog join the selection. Of a Black-Litterman portfolio the
  Markowitz tab takes the assets only, and no longer says that it took the rest too.
- **A download that fails says why** in the Markowitz tab, in a restore and in the
  watchlists, where it was green.
- **Charts**: every asset has its name in *Where the risk comes from* (with 4 to 8 assets
  every other name was missing) and in the rows of the correlation map.
- **Black-Litterman**: an expected return of 8.25% became 8.2% as it was typed: every
  decimal is now kept. The result tells how many views it used: a view with an empty
  cell never leaves the browser, and the result without it looked like any other. The
  capitalizations entered by hand are named under their table, where the source still
  reads *Shares × Close*; the others are in whole units.
- **A watchlist with exchange rates, interest rates or indices** opens in the two
  optimization tabs without them, and a note names them: they were called *not in your
  cache*, also when they were there.
- **A lost connection** keeps the session for an hour. After two minutes every choice
  was lost and, for a visitor not signed in, the private space too.
- Texts and tables: years on the axis of long charts, whole dates (YYYY-MM-DD) in
  every table, empty cells instead of *None*, volumes with thousands separators, long
  names that leave room for the weights, the euro note only for the histories it concerns, the missing input named in
  the Black-Litterman tab, the CSV imports named before they are deleted for good, the
  right reason under a disabled *Calculate frontier*, no more request for a risk-free
  rate once one is chosen, a confirmation after saving or deleting an index group, the
  country (from the catalog) of the histories downloaded before the app kept it.
- **Faster**: a click in the Cache tab with 300 titles takes the server 43 ms instead of
  120 (the euro note read the metadata of every title again each time). The CAPM works on
  arrays: the estimate for 39 titles takes 365 ms instead of 580, with the same results to
  the last digit, and the first calculation with it is about 5% shorter. The other pages
  take the same time as before.
- The guide in the app follows the app again (number of instruments, buttons, sections of
  the Markowitz page), and a test compares them.

## 2026-12-22 (b) — European holidays, charts that match their result, faster targets

- The app knows the holidays of Milan, Frankfurt and London, from the official
  calendars of 2026 and 2027: on those days their histories are neither
  requested nor marked *Stale*. From 24 December to 4 January, 24 checks out of
  36 of a Milan or Frankfurt history asked for a session that did not exist, and
  16 showed it as stale; now none. From 2027 Milan trades on 24 and 31 December.
- A new calculation could show the correlation map (or the selected point) of the
  previous one: what the page remembers was tied to the memory address of the
  result, which Python gives again (once in 24 recalculations in a test). Every
  result now carries its own tag.
- Black-Litterman: the frontier chart wrote *(selected)* next to the minimum
  variance portfolio whatever the objective; it now marks the chosen portfolio.
- Moving the target in the Markowitz tab: each chart is drawn once per result and
  only its numbers are sent again. The server needs 76 ms instead of 344 (40
  assets, 10 years), 152 instead of 708 with the analytics open; in the browser
  (78 assets) the frontier chart follows in 0.22 s instead of 0.43. The charts are
  the same, compared element by element. The first page after a start of the server
  takes 2.90 s instead of 2.83: it loads the new calendars, once.

## 2026-12-22 — The week in progress is not a complete week

- Weekly covariances and weekly or monthly CAPM betas ending *today* counted the
  current week (month) as complete from the morning of its last day, with the
  price of the day before: on a Friday before the close, a four-day return
  entered Σ and β as a full week, and the estimates changed again after the close.
  A period now counts once its last day has a price, or is over (a holiday).
  Analyses that end on a past date do not change.
- This is why two Ledoit–Wolf tests failed on GitHub on Friday 18 December and
  passed on the other days. They now use the end date of the analysis, and new
  tests fix the clock on a Friday, on a holiday and on the last day of a month.
- The expected last value of €STR and SONIA follows the calendars of the ECB
  (TARGET) and of London, the ones already behind r_f: around Christmas, New
  Year, Easter and bank holidays these series are no longer marked *Stale* or
  requested before a new value exists (a third test would have failed on
  26 December).
- Three market-cap tests used a fixed report date, which the app discards after
  400 days: they would have failed from February and from August 2027. Their
  dates now follow today's.

## 2026-12-14 (e) — Clearer wording and a README for reviewers

- The interface says **asset(s)** instead of *title(s)* everywhere (tables,
  charts, legends, help, README tab); portfolios saved with a *Title* column
  are shown with the new header.
- Frontier chart: labels in the right half of the plot are written to the left
  of their point, so *Max Sharpe (optimal) (selected)* is never cut off; same
  build time.
- README: test badge, screenshots, highlights and a table linking each claim
  about accuracy to the test that checks it.

## 2026-12-14 (d) — Portfolio analytics and a cleaner look

- New *Portfolio analytics* section under the selected portfolio (Markowitz and
  Black–Litterman), built only when opened:
  - **where the risk comes from**: weight vs share of the volatility of each title
    (Euler split wᵢ(Σw)ᵢ/σp², adds up to exactly 100%), effective number of titles,
    diversification ratio, largest share of risk;
  - **correlation map** of the covariance the optimiser actually used (after
    shrinkage or the index model), up to 60 titles;
  - **track record** over the sample, labelled in-sample: growth of 1 (linear or
    log scale) and drawdown next to the equal-weight 1/n portfolio, with annualised
    return and volatility, maximum drawdown (peak and trough), total return and
    worst day. Long samples are drawn on ≤ 2,000 dates, always including the
    deepest fall; the figures use every day.
  - About 0.4 s the first time for 40 titles over 20 years, then remembered.
- Shorter header with the key features as badges; accent colour of the charts,
  rounded widgets in both light and dark themes (the theme switch stays); no
  *Deploy* button in the toolbar.

## 2026-12-14 (c) — Load details when opened

- Collapsed sections are no longer built on every run: the Cache column filters
  (active filters keep filtering the rows while the section is closed), the Cache
  and Catalog label editors, the indices of the index model, and the
  Black–Litterman diagnostics, model matrices and frontier chart are built only
  when opened. Cache tab with ~300 titles: open 1.5 s → 1.0 s, rerun 0.55 s → 0.4 s.
- *Override benchmarks* (local CAPM) edits one asset at a time (*Asset to edit*)
  instead of one field per selected asset; overrides of the other assets are kept.
  It opens by itself on the asset to fix when an asset is left without a benchmark.
- The Markowitz eligibility table is remembered until its inputs or the stored
  data change.

## 2026-12-14 (b) — Faster pages

- Stored dates are parsed by a remembered ISO parser (`cache_store.as_date`):
  pd.to_datetime guessed the format of every value (about 1 ms each), the
  main cost of the Cache overview (3.1 s → 0.7 s to build with ~300 titles).
- Each run of the page reads stored metadata under one snapshot: a dataset is
  located and its metadata read once per run. Any write of the process, from
  any thread, clears it (the write counter is bumped after the file is in
  place); writes of other processes are seen by the next run.
- Loops over titles (Cache info editor, euro note, cached titles, end prices)
  take the user's read lock once instead of once per title; lock folders are
  created once per process.
- End prices resolve each FX rate once per currency and day, not per title.
- The frontier chart's Vega-Lite spec is remembered in the session until the
  frontier, the selected portfolio, the names or the zoom change.

## 2026-12-14 — Speed and coherent module names

- Metadata tables (Catalog status, Cache overview, the Markowitz and
  Black-Litterman universe) are built under one storage snapshot and one hold
  of the user lock, and remembered until the stored data change
  (`cache_store.cached_table`, keyed on the writes of this process, the cache,
  seed and workspace folders and the minute). With about 300 cached titles:
  Cache tab rerun 4.1 s → 1.3 s, Markowitz rerun 0.9 s → 0.3 s,
  Black-Litterman rerun 0.9 s → 0.3 s, frontier 3.9 s → 2.5 s.
- The expected last session is computed once per exchange and minute, not
  once per title; nested user-lock checks no longer build paths.
- A legacy cache converted while a table is read is seen at once (a write
  clears the current snapshot).
- Module names: cla.py → critical_line.py, analyses.py → saved_portfolios.py,
  run_slots.py → update_schedule.py; `allocation` is no longer imported as
  `al`, the alias of app_logging.

## 2026-12-13 (b) — Benchmark ETFs in local currency

- Every default benchmark trades on the home market of its index, in local
  currency, and closes with its stocks: ACWI (MSCI ACWI, USD, the index
  currency; global), OEF (S&P 100 itself, USD; no longer an S&P 500 proxy),
  EXS1.DE (DAX, EUR), MIBA.MI (FTSE MIB, EUR), CUKX.L (FTSE 100, GBp). All have
  at least five years of history (5.7 to 26). seed/ and the catalog ship them;
  IUSQ.DE, SXR8.DE and SXRW.DE are no longer shipped (usable as custom
  benchmarks with *Fetch benchmark histories*). Fund sizes from Yahoo: no manual
  values needed.
- Saved settings and backups with the previous defaults load with the new
  ones; a benchmark typed by the user is kept.
- Markowitz: the Coverage filter starts with every title that has at least 5
  years of history (5-10, 10-20 and 20+ years), so the benchmarks are listed.

## 2026-12-13 — Index-model covariance, one Ledoit–Wolf, clearer views, file names

- **Index model** covariance (Sharpe; Benninga & Mofkadi, *Financial Modeling*,
  §12.5) in Markowitz and Black–Litterman: σᵢⱼ = βᵢβⱼ cov(index of i, index of
  j), sample variances on the diagonal. *Global*: every title on MSCI ACWI
  (IUSQ.DE). *Local*: each title on its market's index, resolved as in the local
  CAPM (a title outside every group uses the global index, stated). Index prices
  come from the cache, in the analysis currency, on the titles' dates; the
  betas and the index of each title are shown.
- **Ledoit–Wolf**: only the scaled-identity estimator (the most used) is kept;
  saved settings with the constant-correlation or single-index targets load as
  Ledoit–Wolf.
- Black–Litterman offers the covariance estimator and return frequency again
  (also used for Σ of the posterior).
- Black–Litterman views in two tables: **absolute** (asset, expected return,
  uncertainty: no comparison column) and **relative** (asset, versus,
  outperformance, uncertainty).
- Coherent file names: `tab_markowitz.py` (was optimizer_tab.py),
  `black_litterman_settings.py` (bl_settings.py), `covariance.py`
  (shrinkage.py; adjusted beta moved to capm.py), COVARIANCE.md (SHRINKAGE.md);
  tests named after the tab or module they cover, audit regressions as
  `test_regressions_*`. The entry point `ohlcv_app.py` keeps its name (the
  Streamlit Cloud deployment points to it).
- Data workflow: a late scheduled run after midnight serves yesterday's slot.

## 2026-12-12 (b) — Point-in-time fixes: fund sizes, risk-free rate, CSV imports

- ETF and fund capitalizations move the fund size with the price **in the fund
  currency**: a quote in another currency (SXRW.DE, EUR quote of a GBP fund) is
  converted at the cached exchange rate of each day. Without that rate, or with
  an unknown currency, the value is missing with the reason (manual in
  Black–Litterman); it appears once the FX series is stored. Stored market caps
  of the previous version are computed again.
- Black–Litterman uses only data known at the end date: a fund size retrieved
  after it is not moved back (the Cache tab still shows the size at the last
  Close). A provider reference date (`as_of`), when given, is kept apart from the
  retrieval date. Yahoo's current market caps stand only for an end date of
  today, for the Fetch button and for the prior (also in a saved analysis
  reopened later); the Close may still precede the end date by up to 7 days.
- Own records of instruments outside the catalog are renewed once a quarter old
  (at most monthly attempts); a failed renewal keeps the last valid record.
- Out-of-sample check: the estimation uses the market r_f known at the split
  date (custom rates kept), the cash part earns the rate known at the start of
  each day; an unusable rate at the split is explained. The α or target return
  still comes from the full-sample choice (stated in the description).
- CSV imports with infinite prices are refused before saving (an existing valid
  series stays), with the same rule as the backup restore (`check_prices`), so an
  import the app accepts can always be restored.
- Workflow comment: the seed update covers the core series and
  `seed/extra_tickers.txt`, as documented.

## 2026-12-12 — Market capitalizations at the end date (Black–Litterman), faster downloads

- Shares outstanding (Yahoo, as reported, with the stock splits) of the 281
  catalog stocks ship in `catalog/shares.json`, rebuilt weekly by GitHub Actions
  (`tools/build_shares.py`); other stocks: *Fetch / refresh market
  capitalizations*, stored in their cache metadata (`shares.py`).
- The market-cap reference is filled automatically: shares of the last report on
  or before the end date, restated with the splits up to the last stored price,
  × Close of that date; minor units converted, FX of the end date. Historical end
  dates now work; the current Yahoo market cap remains a fallback for an end date
  of today only. Checked on real data: AAPL 2021-06-30 2.29 T$, today's values
  equal Yahoo's market cap.
- The market capitalization is in the cache for every stock, ETF and fund:
  every save of prices (download or update) stores it at the last Close in the
  metadata (`market_cap`: value, currency in the major unit, date), shown in the
  Cache tab (*Market cap (bn)*, currency, date). ETFs and funds: fund size
  (Yahoo total assets; justETF for IUSQ.DE and SXR8.DE, which Yahoo lacks)
  moved with the price since its date, flows ignored. Catalog instruments ship
  with their data; any other gets it with its first download or update (asked
  again at most monthly while missing). Currencies, rates, indices and CSV
  imports have none.
- Black-Litterman reads the capitalizations from the cache (remembered across
  reruns, no request); *Fetch missing market capitalizations* asks Yahoo only for
  the titles without a value, in parallel.
- Downloads ask Yahoo for prices only: no shares request, and catalog metadata
  also for a single ticker (no Ticker.info request): about 0.6 s per new stock
  instead of about 2 s.
- Dead code removed: `storage_report`, `export_csv_bytes`, `set_status_hook`,
  `capm.returns_from_prices`, an unused import and variable.
- A missing expected return in the Black–Litterman calibration is a warning.

## 2026-12-12 — Theory and speed audit (Benninga & Mofkadi, 5th ed.)

- **Covariance from weekly returns across closing times.** New *Covariance
  returns* setting (Automatic / Daily / Weekly, Markowitz and Black–Litterman).
  Automatic uses weekly returns (last common price of each week, ×52) when the
  titles close in different regions (Americas / Europe / Asia-Pacific, by ticker
  suffix) and there is at least a year of weeks: daily close-to-close returns of
  markets that close hours apart understate their covariance (AAPL vs SXR8.DE:
  daily correlation 0.32, weekly 0.59). μ stays on daily returns ×252.
- **CAPM premium over the same dates.** Historical ERP = mean(R_m,t − r_f,t) ×252
  with r_f,t the rate of the chosen series at each date (not today's rate minus a
  ten-year mean: −1.1 to −1.9 pp at the end of 2026); betas on excess returns.
  The CAPM line still starts at today's r_f.
- **Critical line algorithm** (`cla.py`) for every frontier without a gross
  limit or borrow cost (long-only or per-title limits, shorts included): the
  exact corner portfolios, with grid points, typed targets (return or
  volatility) and the max-Sharpe portfolio in closed form, each certified by
  the KKT conditions. n = 300 long-only 2.1 s → 0.28 s; 10% caps 11.4 s → 0.36 s;
  volatility target 0.1 s → 0.004 s. The point-by-point engines remain the
  fallback.
- Clarabel: matrices built once per frontier, multipliers taken from its duals
  (NNLS only as fallback), one tight-tolerance retry before giving up a point;
  gross limit + borrow cost n = 200: 15.8 s → 7.6 s.
- **Ledoit–Wolf constant correlation (2004) and single index (2003)** covariance
  estimators, cross-checked against the authors' code.
- **VaR**: labelled in-sample; optional out-of-sample check (estimate on the
  first 70% of dates with the same settings and selection rule, measure on the
  remaining 30%).
- Black–Litterman: the confidence → Ω mapping is credited to Walters' closed
  form, not Idzorek's iterative method (formula unchanged).

## 2026-12-08 — Integrity audit, cache-first, download engine, Adjusted Close option

- **Use Adjusted Close only** (Markowitz and Black–Litterman, on by default): off,
  a title without Adjusted Close uses its Close (price only, dividends not
  included); the titles on Close are listed in the eligibility table and in the
  result notes. Adjusted Close is always used where it exists.
- Corporate actions: re-adjustments detected on 10 overlapping sessions; a failed
  replacement keeps the last valid history (`adjustment_pending`), never mixes
  adjustment bases; truncated replacements rejected; special dividends up to
  100% of the price kept.
- Dataset generations: the Parquet footer carries the digest of its write; a
  JSON left from another generation (crash between the two renames, even with
  the same row count) is detected, the metadata rebuilt from the Parquet file
  and the series flagged by the storage check.
- Single downloads started from the UI (risk-free refresh, CAPM and BL
  benchmarks) run as a job of their own (`cache_store.own_job`): their counters
  and errors never touch the module-level state shared by every session.
- Cache exports: Close / Adj Close read only that column from each file; the ZIP
  is built one instrument at a time (full histories never all in memory).
- Black–Litterman states that market capitalizations are current values, not
  point-in-time.
- Cache-first: current cached data is served with no provider request and no
  metadata write.
- One download engine (`cache_store.fetch_many`): 6 workers, shared pacing
  (0.15 s between Yahoo calls, slowed to 1 s after a rate-limit answer),
  backoff with jitter for transient errors only, per-job errors and counters,
  one workspace write per job. Measured live from an empty cache, 100 tickers
  with Adj Close: 27.2 s at the former 0.25 s / 4 workers, 16.9 s now; no
  rate limit at either pace.
- Markowitz speed (measured on the local cache, 5 years, EUR; eligibility +
  panel + frontier): 50 titles 1.57 s → 0.80 s, 100 titles 3.35 s → 1.26 s,
  200 titles 7.1 s → 2.67 s.
  The global minimum-variance portfolio is solved by the exact active-set
  (KKT) method from the unconstrained solution (SLSQP only as fallback); one
  exchange rate per currency instead of one per title; the eligibility table
  reads the price column the panel uses (read once); faster Parquet reads;
  each dataset resolved once per calculation (`cache_store.snapshot`).
- €STR is expected from 16:00 Frankfurt of the next business day (was 09:00):
  the ECB data API can lag the 08:00 CET publication by hours (8 Dec 2026:
  Monday's value still missing at 13:07 CET), which showed €STR as stale.
- Adj Close & Dividends download options visible and ticked by default: in
  the Catalog for *Add to my cache* and *Load*, in the Cache tab for Update,
  Download full history and Extend history.
- Eligibility shared by Markowitz and Black–Litterman: Adjusted Close and FX
  coverage (≥ 95% of the title's dates) checked.
- Scheduled update at 18:15 (after the European closes) and 22:45 Rome;
  dependency-free preflight; OS lock instead of a marker a crash left behind.
- FX path chosen by coverage; core-import migration renames ticker keys only;
  worker threads bound to their workspace; activity marker for anonymous
  folders; backup restore decodes histories once and keeps the import time;
  stronger export versions; bounded autofit; registry states the distribution
  policy only when the fund name does; two unused functions removed.

## 2026-12-08 — Dependencies, logging, storage check, Local CAPM, index groups, exports

- Dependencies: `requirements.txt` is the only runtime manifest (the duplicate
  `pyproject.toml` that made Streamlit Cloud warn is removed); `pyarrow==24.0.0`
  (seed Parquet files read and written with it); devcontainer on Python 3.13
  without a second Streamlit install. New *Tests* workflow: `pip check` + pytest
  on every push and pull request.
- Repository hygiene: `seed/.locks/` untracked and ignored (`**/.locks/`); the
  data workflow adds only `seed/*.parquet`, `seed/*.json` and
  `seed/extra_tickers.txt` and fails if a lock or temporary file is staged; push
  retried after a rebase.
- Logging: one `portfolio_builder` logger tree, UTC, no duplicate handlers,
  privacy redaction, `PORTFOLIO_LOG_LEVEL`. Storage integrity summary at start
  (original vs rebuilt metadata, mismatches, orphans, corrupt files, stale
  series), startup timings, download summary / timing / rate-limit lines; the
  download shows what it is waiting for during a Yahoo rate-limit pause.
- Local CAPM: an asset that is itself a configured benchmark (e.g. MIBA.MI with
  the FTSE MIB benchmark MIBA.MI) is its own benchmark (beta = 1) instead of
  asking for "Benchmark for MIBA.MI"; one resolver for the tab and the engine
  (override › itself › index groups › explicit); a compact Asset / Benchmark /
  Assignment table; overrides optional (a choice list when the groups disagree).
- Index registry with stable ids; CAPM local-benchmark settings stored as
  `mk_capm_local_<id>` (earlier positional keys migrated in saved portfolios,
  backups and the session).
- My index groups: private groups (optional benchmark) and memberships, edited
  after loading in the label editors and in Cache → My labels; "(mine)" in the
  Index column and filter; in the workspace backup; never committed.
- Cache: visible *Download Close*, *Download Adj Close*, *Download OHLCV + Adj +
  Div* (wide CSV or ZIP) and *Fetch / repair Adj Close*. An Adj Close export no
  longer silently uses Close for tickers without Adj Close: they are left out and
  listed. A prepared file is dropped when the selection, format or data change.

## 2026-12-07 — Earlier benchmarks no longer shipped

- ACWI, OEF, IMIB.MI and ISF.L are removed from the core series, seed/ and
  the catalog: the core data are 13 series (5 exchange rates, 3 risk-free
  rates, the five accumulating benchmarks IUSQ.DE, SXR8.DE, EXS1.DE, MIBA.MI,
  SXRW.DE); catalog: 294. An analysis that uses one of them treats it as a
  custom benchmark, downloaded only with *Fetch benchmark histories*; it is
  never silently replaced by another ETF.
- Second daily market-data update at 22:45 Rome, after the New York close
  (16:30 ET): exchange rates and ^IRX no longer show as stale every evening
  until the next afternoon run. Triggers at minutes 23 and 53, 14-22 UTC.

## 2026-12-07 — Private labels after loading, accumulating benchmarks

- Labels are set after loading, never before: the "Edit my labels before
  loading" editors (typed tickers, catalog selection, CSV ticker list, CSV
  price history) are removed. After a download, in both the compact and the
  detailed view, and after a CSV history import, an editor of the instruments
  just loaded sets name, type, currency, country, sector and industry; the
  Cache tab's "My labels" does the same at any time. Labels are private to the
  user, validated against Yahoo Finance and kept by updates; country and
  industry are editable everywhere.
- The scheduled market-data update triggers at minute 23, 14:23-22:23 UTC
  (GitHub dropped the 14-19 UTC runs at minute 0, leaving histories stale).
- No Streamlit "default value but also set via the Session State API" warning
  when a backup or saved analysis restores settings (.streamlit/config.toml).
- Dead code removed: workspace.is_anonymous, watchlists.duplicate,
  catalog.STATUSES.
- Cache tab: "My labels" follows the search, filters and sort of the table
  above, with its own search; the editor is rebuilt when the rows change, so an
  autosaved edit always goes to the ticker shown.
- Markowitz: the Coverage filter starts at 5-10 years and can be cleared; it
  only filters the list, the analysis period is unchanged.
- Default beta benchmarks are accumulating EUR listings: IUSQ.DE (MSCI ACWI,
  Country WORLD), SXR8.DE (S&P 500 proxy for the S&P 100 group, stated in the
  UI), EXS1.DE, MIBA.MI, SXRW.DE. Real histories in seed/ (17 core series);
  ACWI, OEF, IMIB.MI and ISF.L stay shipped for saved analyses. Catalog: 298.

## 2026-12-07 — Beta benchmarks shipped, CAPM defaults, faster downloads

- The five default beta benchmarks (ACWI, OEF, EXS1.DE, IMIB.MI, ISF.L in GBp)
  are core series: real histories in seed/ (13 core series), updated by the
  scheduled job, usable offline on first start without "Fetch benchmark
  histories". IMIB.MI has no Yahoo sessions from 2025-05-21 to 2026-03-05
  (provider gap, not filled).
- New CAPM/Hybrid analyses default to weekly beta returns and the historical
  market risk premium; Daily/Monthly and Manual stay selectable, and saved
  analyses reopen with their own settings.
- "Remove ineligible assets from selection" in Markowitz; historical CVaR with an
  exact tail mass; weekly data rejected by the daily historical premium; cross
  FX rates checked leg by leg on the valuation date.
- Downloads: catalog metadata reused for multi-ticker loads (no Yahoo info
  request per known instrument); adaptive Yahoo pacing (0.25 s between
  requests, 1 s for two minutes after a rate-limit answer; retry waits
  unchanged). Measured on 300 tickers: first download 425 s -> 157 s,
  incremental update 180 s -> 87 s, same coverage.

## 2026-12-07 — Optional shrinkage estimators (Markowitz)

- Ledoit–Wolf covariance (scaled-identity target, intensity estimated from the
  data, NumPy only) selectable next to the historical sample covariance, with
  any expected-return estimator. Adjusted CAPM beta toward 1 (target weight 1/3
  by default when enabled). Both off by default; Black-Litterman unchanged.
- Settings, intensity and raw/used betas shown in Data and method, saved with
  portfolios and backups and restored on reopen; changing them discards the
  result. See `SHRINKAGE.md`. Ledoit–Wolf checked against scikit-learn in the
  tests (dev only, not a production dependency).

## 2026-12-07 — CAPM and global benchmark

- Add CAPM and hybrid expected-return estimation in Markowitz; historical mean and covariance remain the default. Global ACWI or configurable local ETF proxies, explicit benchmark fetch, beta diagnostics, optional comparison. Persist and validate inputs.
- Add ACWI to the logical core and existing scheduled update; expand FTSE 100 metadata to 100 members, total 290 instruments. Real ACWI history in seed/ (9 core series); FTSE 100 metadata verified on Yahoo (see `CAPM_VALIDATION.md`).
- Distinguish effective annual risk-free rate and arithmetic annual rate in the shared UI.
- A private CSV import whose symbol is now a core series (e.g. a user's own
  "ACWI") is renamed "ACWI-CSV" together with the user's watchlists, labels and
  saved portfolios that used it; a backup containing one restores it under that
  name. Nothing is hidden or lost (before, the core series hid the file and a
  restore skipped it).

## 2026-12-06 — Black-Litterman stability follow-up

- Use OS-owned locks rather than age-based lock stealing; report ticker fetch
  timeouts instead of bypassing a live owner. Stable lock sidecars are outside
  restored private directories. Restart all processes when upgrading.
- Guard private snapshots and status access during restore, with recovery
  before the first private read/write after a crash. Busy workspaces are not
  interpreted as empty when deciding whether to delete shared data.
- Validate BL saved settings before import/restore or applying them to widgets.
  Persist requested return/volatility/CML allocation independently of the result;
  explicitly resolve unavailable or missing legacy targets.
- Include actual capitalization currencies and the saved reference weights in
  prior invalidation. Do not silently use invalid converted capitalizations.
- Windows: lock sidecar paths no longer depend on `Path.resolve()` (which can
  return the `\\?\` form): concurrent writers share one lock again.
- Add regression tests for these cases; see `LOCAL_VALIDATION.md`.

## 2026-12-06 — Black-Litterman optimization

- New tab **📈 Black-Litterman optimization** (lazy, like every tab; its own `bl_`
  state, independent of Markowitz): reference portfolio (market capitalization,
  historical Max Sharpe, GMV, equal, saved, custom), four calibrations of the
  risk aversion (reference return, manual, external benchmark such as the ACWI
  ETF proxy, anchor asset), textbook views (Benninga–Mofkadi, target or additive,
  global confidence) or Bayesian views (absolute, relative, group, individual
  confidence, τ, historical or posterior-predictive covariance). The posterior
  goes to the existing frontier engine, constraints, VaR/CVaR and allocation.
  Nothing is downloaded unless asked (capitalizations, benchmark).
- `black_litterman.py`: pure NumPy estimators; checked against the worked
  examples of `BLACK_LITTERMAN.md` and an independent implementation of the
  Bayesian posterior.
- Saved Black-Litterman portfolios keep every assumption; *Open in
  Black-Litterman* (Saved portfolios tab) puts the universe, every input and
  the views back in the form. They are part of Workspace Backup & Restore.
- Watchlists: *Open in Black-Litterman*. Catalog: search box next to the
  coverage. FX: a conversion that overflows or turns a price non-positive is
  refused. Restore with *Replace* off does not import a CSV history over a
  public instrument of my cache (nor its labels).
- Tests: `tests/test_black_litterman.py` (engine), `tests/test_black_litterman_tab.py`
  (AppTest: both methods, save, reopen with the settings, backup round trip,
  Markowitz unaffected), FX overflow and restore collision cases.

## 2026-12-06 — Stability release: correctness, data integrity, reliability

A stability release, not a feature update. Each bug below was first reproduced
by a test that failed on 2a76765 (`tests/test_stability.py`), then fixed at its
cause.

**Data integrity**
- **Saved portfolios named "index" destroyed the others.** The file of a
  portfolio was named after it, and the index was `index.json`: a portfolio named
  "index" (or "Index" on Windows/macOS) overwrote the index or was overwritten by
  it, and "Tech" and "tech" shared one file. Portfolios are now stored under a
  random id (`pf_…`), the index is `_index.json`, and a name is never a path:
  Unicode, 120 characters, "con", "../x", names differing only in case all work.
  Files of earlier versions keep their id; a portfolio stored as `index.json` by
  an earlier version is moved to an id of its own (idempotent, nothing deleted).
  Invalid ids are refused with a clear error. Download file names come from the
  portfolio name.
- **Restore with *Replace* off overwrote data.** A restored "Tech" became
  "Tech (restored)" and replaced an existing "Tech (restored)"; restored portfolios
  could replace by name; existing cache preferences were overwritten. Now nothing
  existing is overwritten or deleted with *Replace* off: names compared ignoring
  case, "name (restored)", "name (restored 2)"… (portfolios "name (2)"…),
  duplicates inside one backup renamed too, preferences / labels / CSV imports
  kept; the report lists what was renamed. The CSV import no longer replaces an
  instrument of my cache unless *Replace* is ticked.
- **Restore is one transaction** (validate → stage → commit): everything is
  validated first (types, names, tickers, dates, currencies, preferences, finite
  numbers in the input ranges, weight limits, JSON without NaN/Infinity, imported
  histories: numeric, finite, no duplicated dates; ZIP: no symbolic link, no
  duplicate or encrypted member, besides the existing name, size and ratio
  checks), then the private folder is copied aside and restored byte for byte on
  any error; a restore interrupted by a crash is rolled back at the next start.
  Backups of earlier versions still restore.

**Correctness**
- **VaR / CVaR dropped losses of 100% or more.** Multi-day returns were
  `exp(Σ log(1 + r)) − 1`: a day at −100% or below gave −inf/NaN and the window
  was silently dropped (5 windows of 396 in the test). Now `risk.horizon_returns`
  stops compounding at insolvency (the window's return is the loss to that day; a
  later gain never "recovers"), total loss (−100%) and negative net worth (below
  −100%, short positions or leverage) are flagged, non-finite returns raise a
  clear error, too short samples say how many returns there are, and VaR ≤ CVaR
  with threshold = −VaR. Ordinary results are unchanged (equal to the old formula
  to 1e-14; the benchmark grid of 48 VaR/CVaR values is identical).
- **"In my cache" ignored the requested coverage.** An instrument stored with 1
  year was "In my cache" when 20 years or Full history were requested, and the
  estimate said 0 downloads. New statuses: **More history needed** (one download
  extends it) and **Imported (private)** (never downloaded). Coverage follows the
  request, so a recent IPO downloaded with Full history is not asked again.
- **Exchange rates of 0, negative, infinite or non-numeric values were used**
  (and inverted: 1/0). Rates are cleaned first (numeric, finite, > 0, one per
  date), the latest valid past rate within 7 days is used, never 1 and never a
  later rate; the Status counts the dates without a rate.
- **Frontier inputs**: NaN/inf in μ or Σ, an asymmetric Σ or a non-finite r_f
  now give a clear message instead of a solver failure. The engine is unchanged:
  μ, Σ, the long-only, short and capped frontiers, max-Sharpe weights, the
  FX-converted prices and the aligned panel are identical to 2a76765 on a
  6-asset benchmark (every number compared).
- **Irregular samples**: *Data and method* reports aligned dates, returns,
  returns per year, intervals of 1 / 2 / 3+ business days, weekdays without a
  common price and the share of each title's prices lost to the alignment, with
  a warning when the sampling is irregular (the ×252 annualisation is kept).

**Reliability**
- **Lost updates**: watchlist add / create / rename / delete were read-modify-
  write without a lock: 12 concurrent additions kept some, and concurrent
  creation of one name made several watchlists. Every write of a user's private
  data now runs under one re-entrant lock per user, across threads and
  processes, taken over only from a crashed holder; one download per ticker at a
  time on the server (a second session waits and reads the cache).

**Performance**
- CSV import: the *Show charts and detailed information after download/import*
  option applies to it too (off by default: no history read back, no chart).
- Details on: the *Last trading day* table and each *Detail* are panels; a
  history is read only when its panel is opened (before: every history read
  twice on each rerun).

**Tests**: `tests/test_stability.py` (83) and `tests/test_quant_edge.py` (21):
odd names, legacy files, restore naming / validation / rollback / crash
recovery / dangerous ZIPs, VaR at −100% and beyond, short and leverage,
confidence levels and horizons, coverage statuses, FX validity, thread and
process concurrency, same-ticker downloads, closed-form two-asset frontier,
negative r_f, singular Σ, zero volatility, infeasible limits, invalid inputs,
alignment diagnostics. Tests that located a portfolio file by its name now look
it up by name (`analyses.find`).

## 2026-12-06 — One Index filter, uniform filters

- The market-group filter is called **Index** again, as its column and as in the
  Watchlists tab, in Catalog, Cache, Watchlists and Markowitz. No single-choice
  group selector is left anywhere (*Market group*, *Select entire index*, *Use
  group*): their session state (`cat_group`, `mk_uni_grp`) is removed when an
  earlier session is opened.
- Every selection-table filter (Index, Country, Sector, Currency, Asset class,
  Cache) is empty by default, shows **All** when empty (as the Cache column
  filters) and means no restriction; within a filter any of the chosen values
  (OR), between filters all of them (AND). *Select all filtered* is the only bulk
  selection; nothing is selected by default.
- Readability (found on Streamlit Cloud, 1536 px): the filters stood four to a
  row next to the search box, about 130 px each, so two chosen indices went
  past the edge of the field and a long sector ("Communication Services") was
  cut. Now the search box has its own row and the filters stand three to a row
  (stacked on phones), and a long value wraps inside its chip. Checked in the
  browser with the four indices and two long sectors chosen: no chip cut or
  outside its field at 1536, 683 and 390 px.
- Tests: the examples Index empty + Technology, Index empty + EUR, S&P 100 +
  DAX 40 + Technology, all filters empty; no single group selector and empty
  filters in the four tabs; the removed state is dropped.

## 2026-12-06 — Market groups: multiple choice

- **Market groups** (S&P 100, DAX 40, FTSE MIB, FTSE 100) is one multiple-choice
  filter, the same in Catalog, Cache (column filters), Watchlists and Markowitz:
  none chosen (default) = every instrument of the table; one or more = the
  instruments in any of them (union; an instrument in two groups is listed
  once). Each group can be removed with its ×, or all at once; the Cache *Reset*
  clears it too. Fixed order, the same four options everywhere; earlier group
  names left in a session are read as the current ones.
- **A filter only.** Choosing groups selects, downloads, adds to the cache,
  changes a watchlist or computes nothing. *Select all filtered* selects the rows
  matching the active filters; the selection is kept when groups are added,
  removed or cleared. Markowitz still starts with no asset selected.
- **Single-choice selectors removed**: Catalog *Market group* + *Select entire
  index* and the Markowitz source *Market group* + *Use group*. The same result:
  choose the groups, then *Select all filtered*.
- One implementation: `catalog.group_options` / `catalog.in_groups`, used by the
  table filter (`ui.pick`, via `catalog.filter_frame`) and by the Cache column
  filter (`table_tools.column_filters`). The Cache filter now matches membership
  (before: the exact text of the Index column).
- Readability: the chosen values of a multiselect wrap onto more lines instead
  of a single scrolling line where the first ones were hidden (`ui.STYLE`).
  Checked in the browser at 390 px: four groups on two lines, one removed
  (231 → 191 instruments), all cleared (239 of 239), nothing selected.
- Tests: 6 new (`tests/test_market_groups.py`: empty, single, multiple, all,
  duplicates, removal and reset; Catalog, Cache, Watchlists, Markowitz).

## 2026-12-06 — Readability and responsive layout

- **Cache metrics cut ("2026-12-…").** Root cause: four fixed `st.columns` per
  row, and Streamlit cuts metric values with "…" when a value is wider than its
  column. Now `ui.metric_row`: metrics in a wrapping row that moves to the next
  line when the width is short, at the same font size. Applied to Cache (counts /
  dates and storage, market-data updates), Catalog summary, Markowitz metrics and
  VaR, Saved portfolios and single-instrument views.
- **Labels never cut.** Metric values and labels, checkbox / toggle labels and
  button labels wrap instead of ending in "…" (one CSS rule in `ui.STYLE`, the
  only CSS of the app). Rows of buttons and options are wrapping rows
  (`ui.flow_row`), so "Select entire index", "Select all filtered", "Also
  download Adj Close & Dividends" and the Cache actions are readable at any width.
- **Contrast.** Captions at 80% opacity instead of 60%: 7.2:1 on the light theme
  (was 3.9:1, below WCAG AA), 10:1 on the dark theme (measured in the browser).
- **Formats.** Dates YYYY-MM-DD, timestamps YYYY-MM-DD HH:MM (`ui.fmt_time`, no
  seconds), the time zone in the label ("(Rome)") or in the help (stored update
  times follow the server clock: UTC on Streamlit Community Cloud). Weights and
  percentages in tables `12.34%` like the metrics (shown ×100 on a display copy:
  exports, CSV downloads and saved portfolios are unchanged); amounts and prices
  with thousands separators (`1,234,567.89`). Saved portfolios: the date comes
  first in the title, without seconds.
- **Charts.** Axis labels never overlap (greedy label overlap, 12 px labels, 13 px
  titles); the frontier legend uses 4, 2 or 1 columns depending on the chart
  width (it was clipped on phones); point labels have a white halo, so they stay
  readable over lines.
- **README.** The app map wraps (lines ≤ 78 characters) and long formulas are
  split over two or more lines: nothing scrolls sideways on phones.
- **Verified in the browser** (local preview, 151 assets: S&P 100 + FTSE 100,
  151-asset frontier, capital 123,456,789, long portfolio name, 151-asset
  watchlist, every expander open, invalid tickers with long error messages): no
  cut text, clipped label or page overflow in the 6 tabs at widths 312, 390, 683,
  768, 1024, 1366, 1536 and 1920 px, light theme; dark theme checked at 1536 and
  390 px. Browser zoom was reproduced by the equivalent CSS width (1920 px at
  150% = 1280, 1366 at 150% = 911, 1024 at 150% = 683, 390 at 125% = 312), not
  with the browser's zoom control.
- **Known limits.** Number inputs (capital, amounts) use the browser's locale
  separators (native input field); very wide tables scroll sideways rather than
  squeezing columns; the page keeps Streamlit's centered layout.
- Tests: 5 new (`tests/test_ui_readability.py`); Markowitz table tests read
  weights in percentage points.

## 2026-12-06 — Fast downloads, optional charts

- Catalog tab: **Show charts and detailed information after download**, off by
  default (applies to *Add to my cache* and *Load*). Off: download, check, save
  and add to my cache, with a progress bar, then a compact summary
  (successfully downloaded, already available, failed downloads, total execution
  time). No chart, last-day table, statistic or info editor is built, histories
  are not read again after saving and none is kept in memory between two
  downloads. On: the former view; the per-instrument charts are built only when
  their expander is opened.
- Benchmark (AppTest, fake Yahoo with 10-year histories, so network time is not
  included; before = be66181, details always built):

  | Instruments | Before: total / post-download / peak / charts | After, off | After, on |
  |---|---|---|---|
  | 1 | 3.28 s / 3.11 s / 32.2 MB / 1 | 0.25 s / 0.11 s / 1.3 MB / 0 | 3.32 s / 3.15 s / 32.2 MB / 1 |
  | 10 | 10.91 s / 10.26 s / 36.6 MB / 10 | 0.89 s / 0.12 s / 1.8 MB / 0 | 1.48 s / 0.71 s / 6.1 MB / 0 |
  | 50 | 44.97 s / 41.34 s / 59.4 MB / 50 | 4.22 s / 0.15 s / 1.9 MB / 0 | 5.19 s / 1.32 s / 12.6 MB / 0 |
  | 100 | 87.50 s / 80.08 s / 83.1 MB / 100 | 7.96 s / 0.19 s / 2.1 MB / 0 | 9.48 s / 2.01 s / 20.5 MB / 0 |

  Requests: one history download and one info request (currency and name, needed
  for the metadata) per new instrument in every case; no additional request.
- Tests: 2 new (default off: no chart, no table, one history read per
  instrument, no info request for instruments already available; on: charts
  built only when opened).

## 2026-12-06 — Core data and catalog cleanup

- **Core data: 8 series.** Exchange rates EURUSD=X, GBPUSD=X, GBPEUR=X, GBPCHF=X,
  GBPJPY=X and risk-free rates ESTR, ^IRX, SONIA (`indices.core_tickers()`). `seed/`
  holds only these (1.3 MB); the daily 16:00 Europe/Rome update covers them plus
  the symbols of `seed/extra_tickers.txt` (and, locally, the personal assets with
  automatic updates on).
- **^FTSE removed** from the seed, the catalog, the protected core list and the
  automatic update. It is no longer core: it can be added like any symbol with
  *Add custom ticker* (London calendar kept), imported from CSV, and stays in any
  watchlist, saved portfolio or personal cache that lists it. Nothing personal is
  deleted. The FTSE 100 components are unchanged (50 stocks).
- **Market group names**: S&P 100, DAX 40, FTSE MIB, FTSE 100 (were "FTSE MIB 40"
  and "FTSE 100 (top 50)") in the catalog, filters, group selectors and docs; same
  components. An earlier name kept in a session (group selector, Index filter) is
  read as the new one. `indices.FTSE100_TOP50` is now `indices.FTSE100`.
- Tests: 3 new (8 core series, ^FTSE downloadable by hand and not core, earlier
  group names).

## 2026-12-06 — Hotfix: storage resolution (SONIA shown stale on Streamlit Cloud)

- **Cause**: `_read_paths` chose the Parquet file and the JSON metadata
  independently, so `seed/SONIA.parquet` (up to 2026-12-02) was read with an orphan
  `cache/SONIA.json` (up to 2026-12-01). The orphan was written by a routine check
  of a seed history: `_write_meta` always wrote to `cache/`, without the Parquet file.
  Any core series (exchange rates, rates, index) could be affected, not only SONIA.
- **Resolver**: a dataset is a Parquet + JSON pair of ONE layer (private import,
  shared `cache/`, read-only `seed/`); a JSON without its Parquet is ignored.
  Metadata that is missing, corrupt or inconsistent with its Parquet file (row
  count) is rebuilt from the Parquet file. Between the shared copy and the seed: a
  longer history (earlier start) is never hidden, otherwise the later last date
  wins, with the same dates a correction saved later wins. Nothing is deleted.
- **Writes**: structural metadata (rows, from, to, digest, ...) is written only by
  `save_cache`, together with the Parquet file, under a per-dataset lock; other
  fields are updated on the metadata as it is on disk (a concurrent save of newer
  data is never rewound; on Windows a lock file being deleted is now "busy", not an
  error). The operational state of a seed history (last check,
  last failure, ...) goes to `cache/<stem>.state.json`: `seed/` stays read-only.
- **Core series protected**: a CSV import or a restored backup with the symbol of
  a core series (SONIA, ESTR, ^IRX, exchange rates, ^FTSE) is refused, and a private
  file with such a symbol is never read in its place.
- **Diagnostics** in the server log (once an hour): commit running, seed on/off,
  and per core series the layer and files read, last date of data and metadata,
  digest, save time, other copies, orphan metadata, state files, mismatches. No
  personal data or absolute paths.
- Tests: 42 new (`tests/test_storage_layers.py`) on SONIA, EURUSD=X, ^IRX and a
  stock. Quantitative results unchanged (max difference 0.0).

## 2026-12-06 — Privacy, per-user storage, backup, simpler watchlists

- **Per-user isolation** (`workspace.py`): shared public data (catalog, core data,
  public histories — one physical copy) vs a private folder per user
  (`users/<space>/`, ignored by git): my cache list, labels, auto-update preferences,
  CSV imports, watchlists, saved portfolios, update status. Signed-in viewers by a
  hash of the e-mail, each anonymous session by a random token (no shared anonymous
  identity; folders deleted 3 days after the last change). Atomic writes, lock files,
  validated names and ids (no path traversal). Removing an asset from my cache never
  deletes data another user needs; CSV imports are visible to their owner only.
- **Workspace Backup & Restore** (Cache tab, `backup.py`): versioned JSON
  configuration or ZIP with my imports; validated restore (schema, version, types,
  ZIP allow-list, size / ratio / file-count limits) that reports available and
  missing data and never downloads by itself.
- **Coverage**: 1 / 3 / 5 / 10 (default) / 20 years, Full history, Custom date range
  (start and end); `history_start` no longer returns `None` (Full history is an
  explicit sentinel); never truncates; a custom range is not updated after its end.
- **Catalog**: filters Index, Country, Sector, Currency, Asset class, Cache status;
  statuses Not downloaded / Available in shared storage / In my cache / Partially
  available / Stale / Update failed; *Add to my cache* (no download when the history
  is already on the server; the caption counts the network requests); *⭐ Add to
  watchlist*; *Add custom ticker(s)*.
- **Cache tab** = my cache (Core / Personal / Imported): stored range, freshness,
  *Download full history*, *Extend history*, *Remove from my cache*, auto update on /
  off, *Add to watchlist*, export built on request, logical vs server storage.
- **Watchlists simplified**: id, name, assets, created, modified; select / edit (one
  catalog table) / save, rename, delete, download missing data, open in Markowitz;
  import / export in a secondary section. Dashboards and distributions removed.
- **Markowitz**: empty universe by default; *Asset selection*: Manual / Saved
  watchlist / Market group / Saved portfolio; missing instruments listed with
  *Download missing data* or *Use the available ones only*; *Calculate* disabled
  (with the reason) for fewer than 2 assets, impossible limits, pending missing data
  or no risk-free rate; never auto-run.
- **Saved portfolios**: original saved results (never rewritten) vs *Recalculate
  using current data*; JSON export of one / all, import of several files (validated,
  versioned schema); panels read only when opened.
- **Updates**: a manual run before 16:00 Rome no longer blocks the scheduled run;
  outcomes Updated / Up to date / Market closed / Awaiting publication / Stale /
  Failed; a run that crashes still writes its report (committed with `if: always()`);
  *Update failed* shown until the next success.
- **Fixed**: `StreamlitWidgetAlreadyInstantiatedError` on *Clear selection* in the
  Cache tab (selection state now changed only in callbacks, shared by every table);
  *Select all filtered* in the Markowitz universe was undone on the next run; two
  concurrent writes of one workspace could lose an update (fresh read under the
  lock; an unreadable file is never taken as empty, a corrupt one is kept aside).
- Removed unused code (`frontier.eligible_assets`, the default-selection constant,
  the Cache tab portfolio reset, the watchlist dashboard).
- Tests: 48 new (`tests/test_isolation.py`): users, isolation, dedup, deletion,
  concurrency, traversal, backup / restore, unsafe archives, coverage, scheduler,
  publication calendars, failure reports, Streamlit interaction regressions.
  Quantitative results identical to the previous version (max difference 0.0).

## 2026-12-05 — Catalog-first storage (second step): watchlists, universe, cache

- Six tabs: Catalog, Cache, Watchlists, Markowitz optimization, Saved portfolios, README.
- **Watchlists** (`watchlists.py`, `tab_watchlists.py`): create (empty, from the
  Markowitz selection, by import), rename, duplicate, delete, edit from the catalog,
  export / import JSON and CSV, total / cached / missing / stale counts, currency and
  sector distribution, *Download missing data*, *Load into Markowitz*. Stored in
  `watchlists/` (ignored by git), one sub-folder per signed-in viewer (hash of the
  e-mail). Not persistent on Streamlit Community Cloud: export to keep them.
- **Investment Universe** (Markowitz): sources (manual, watchlist, cached market group,
  saved portfolio), filterable table, *Save as watchlist*, available / selected /
  eligible / excluded with the reason (period, insufficient data, unknown currency,
  missing FX conversion). Filters never run the solver.
- **Cache tab**: categories Core / Downloaded / Imported, size, coverage, last update,
  automatic updates on / off, *Extend history*, select all filtered, aggregate metrics;
  core data cannot be deleted; deleting an asset used by a watchlist or a saved
  portfolio asks for confirmation.
- Shared asset picker (`ui.pick`) with filters and a selection kept across filters.
- `tools/update_cache.py` (local scheduler for cached assets), `tools/build_catalog.py`.
- `fx.BASE_CURRENCIES`; removed unused code (`rates.load_estr`, `frontier.RF_SERIES`,
  `Point.variance`, `market_update.is_run_hour`).
- `ARCHITECTURE.md`: layers, dependency graph, persistence, updates, measured
  benchmarks and the quantitative equivalence check (identical results, max diff 0.0).
- Not implemented: custom date range for downloads (fixed periods only).

## 2026-12-05 — Catalog-first storage (first step)

- `catalog/assets.csv` + `catalog.py`: metadata of all 240 known instruments, filtered
  without reading histories; Download tab renamed **Catalog** with search, filters
  (index, country, currency, sector, type, cache status), selection kept across
  filters, *Select all filtered*, *Clear selection*, *Download selected*.
- Minimal seed: only core data (^FTSE, 5 FX pairs, €STR, ^IRX, SONIA); seed/ from 75 MB
  to 1.8 MB. Single stocks are downloaded on demand; their metadata moved to the catalog
  first (no ticker lost). USDEUR=X dropped (inverse of EURUSD=X).
- History period for downloads (default 10 years; 1/3/5/20 years, full); earlier starts
  extend a cached history, later ones never truncate it.
- Parquet with lossless ZSTD level 3 (benchmark: Snappy 77.2 MB, ZSTD-3 55.0, -6 53.4,
  -9 53.3; write 2.3 / 2.9 / 3.8 / 6.5 s; read 0.72 / 0.83 / 0.80 / 0.81 s).
- Daily update: core data always, cached histories with automatic updates enabled
  (`cache_store.set_auto_update`), never catalog-only instruments.

## 2026-12-05 — FTSE 100, GBP and SONIA

- 50 largest FTSE 100 constituents (December 2026 composition, ranked by Yahoo market
  capitalisation on 2026-12-05) and the ^FTSE index in `seed/`, with name, sector,
  exchange, country, currency, index membership (Cache tab), OHLCV, Adj Close, dividends.
- GBp / GBX prices divided by 100 once on conversion; daily jumps of 20× or more are
  reported as unit errors of the source.
- Exchange rates GBPUSD, GBPEUR, GBPCHF, GBPJPY in `seed/` (inverses and crosses derived).
- SONIA from the Bank of England (IUDSOIA, act/365), default risk-free rate for GBP.
- All of them in the daily 16:00 Europe/Rome update; ^FTSE on the London calendar.

## 2026-12-05 — Final stability and consistency audit

- Capital market line on the chart: its extent comes only from `frontier.cml_bounds()`.
- VaR / CVaR: the daily portfolio returns include the short borrow cost (cost / 252
  on the short notional); returns come from Adjusted Close, so dividends are not
  counted twice.
- Optimization results are discarded when the cached data they were computed from
  change (titles, exchange rates, risk-free series, a title's currency), using a
  light fingerprint of file metadata (`cache_store.fingerprint`), never re-reading
  the histories.
- Daily update every day at 16:00 Europe/Rome, weekends included; histories already
  at the last completed session are not requested (no artificial observations).
- The daily update covers every history stored in `seed/`, the public symbols of
  `seed/extra_tickers.txt` and, from the Cache tab, the instruments the user added.
- A `seed/` correction with the same last date now wins over an older local copy
  (content digest and UTC save time in the metadata).
- Custom risk-free rate must be finite and above −100%; a series without a valid
  observation on or before the end date is not available nor the default.
- Clarabel benchmark with solver and KKT certificate timed separately (README).
