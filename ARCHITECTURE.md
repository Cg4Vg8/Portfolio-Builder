# Portfolio Builder — architecture

## 1. Layers

| Layer | What it holds | Where | Read when |
|---|---|---|---|
| **Asset catalog** | every known instrument, metadata only (ticker, name, type, index, sector, industry, country, exchange, currency, first date) — 240 rows | `catalog/assets.csv`, `catalog.py` | Catalog tab, Watchlists, Investment Universe (metadata only) |
| **Active cache** | price histories actually stored: core data shipped read-only, plus what the user downloads or imports | `seed/` (core, read-only) + `cache/` (user, priority) — `cache_store.py` | on demand, column-projected Parquet reads |
| **Investment universe** | the titles chosen for one optimisation | `st.session_state["mk_assets"]`; reusable as **watchlists** (`watchlists/`, `watchlists.py`) | Markowitz tab |

The three are independent: deleting a history keeps the instrument in the catalog
and in watchlists; a watchlist may list instruments that are not cached; the
optimiser uses only the selected titles that are eligible for the period.

Results are separate again: **saved portfolios** (`portfolios/`, `analyses.py`)
store weights and parameters of an optimisation.

## 2. Module dependency graph (direct imports)

```
ohlcv_app ─┬─ tab_download (Catalog) ── catalog, cache_store, csv_import, frontier, fx, indices, ui
           ├─ tab_cache ─────────────── cache_store, market_update, table_tools, analyses, watchlists, indices, ui
           ├─ tab_watchlists ────────── watchlists, catalog, cache_store, market_update, optimizer_tab, ui
           ├─ optimizer_tab ─────────── frontier, constraints, allocation, risk, charts, analyses, catalog,
           │                            watchlists, indices, fx, cache_store, ui
           ├─ tab_saved ─────────────── analyses, optimizer_tab, ui
           └─ tab_readme

frontier ── constraints, allocation, fx, rates, cache_store        (quantitative engine)
constraints ── frontier                                             (Clarabel QP + KKT)
catalog ── cache_store, indices          watchlists ── cache_store, catalog
market_update ── cache_store, indices    rates ── cache_store
cache_store ── indices, rates            ui ── cache_store, catalog
fx, risk, allocation (fx), analyses, indices, table_tools, charts: no project imports
```

Tabs are imported only while open (`ohlcv_app.py`); the engine (`frontier`,
`constraints`, `risk`, `allocation`, `fx`) has no Streamlit dependency.

## 3. Repository structure

```
ohlcv_app.py            entry point: configuration, lazy tab dispatch
tab_download.py         Catalog tab (catalog table, typed tickers, CSV list, CSV import)
tab_cache.py            Cache tab        tab_watchlists.py   Watchlists tab
optimizer_tab.py        Markowitz tab    tab_saved.py        Saved portfolios
tab_readme.py           README tab       ui.py               shared widgets (pick, tables)
catalog.py              asset catalog    watchlists.py       watchlist storage
cache_store.py          storage, downloads, metadata, fingerprints, freshness
market_update.py        the single update/download path (scheduled job and buttons)
frontier.py constraints.py allocation.py risk.py fx.py rates.py   quantitative engine
indices.py              index lists and core tickers
catalog/assets.csv      catalog metadata (public)
seed/                   core data (public): ^FTSE, EURUSD, GBPUSD, GBPEUR, GBPCHF, GBPJPY,
                        ESTR, ^IRX, SONIA, status file, extra_tickers.txt
tools/                  update_seed.py (GitHub Actions), update_cache.py (local),
                        build_seed.py, build_catalog.py
cache/ portfolios/ watchlists/   local, ignored by git
```

## 4. Persistence and privacy

* Public, in git: code, `catalog/assets.csv`, `seed/` (core market data), the
  status of the daily job.
* Private, never in git (`.gitignore`): `cache/` (downloads and CSV imports),
  `portfolios/` (saved results), `watchlists/` (one sub-folder per signed-in
  viewer, named by a SHA-256 of the e-mail, never the e-mail).
* Session state (selections, filters) is per browser session (Streamlit).

**Streamlit Community Cloud.** The container file system is not persistent:
a restart or redeploy empties `cache/`, `portfolios/` and `watchlists/`. There is
no free private storage that the scheduler can reach in this architecture, so:

* watchlists: export (JSON / CSV) and import again;
* histories: downloaded again from the Catalog (only what is selected);
* saved portfolios: export the table (CSV); the analysis settings are kept in the
  JSON of `portfolios/` while the container lives.

Nothing simulates persistence that does not exist, and no paid service is used.

## 5. Automatic updates

* **Core data** — GitHub Actions (`.github/workflows/update-data.yml`), every day at
  16:00 Europe/Rome (cron hourly 14–19 UTC; `market_update.is_due` runs the first
  trigger at or after 16:00 Rome, CET or CEST, once a day; a failed run is retried
  at the next trigger; concurrency group against overlapping runs; a lock file
  against a manual run in the same checkout). It updates `seed/` and commits it with
  the status file (ok / partial / failed; each series updated, up to date, stale or
  failed). Independent of Streamlit.
* **Active assets** — histories in `cache/` with automatic updates enabled
  (Cache tab; on for downloads, never for CSV imports). Updated by the *Update*
  buttons, or by `python tools/update_cache.py` on a computer where `cache/`
  persists (schedule it with the system scheduler). On Streamlit Cloud they are not
  updated while the app is not running.
* **Inactive assets** — catalog-only instruments are never requested.

Rules for every update: incremental (only missing sessions), today's session only
after its exchange closed (London 17:00 local, so not at 16:00 Rome), weekends and
already-current histories not requested (no artificial observations), re-adjusted
histories (splits / dividends) downloaded again, retries with backoff, Yahoo rate
limit pauses and early stop, no fallback presented as success.

## 6. Measurements (2026-12-05, same machine)

Before = commit 9fcb86d (all stocks in `seed/`), after = this version; app
benchmarks run on clean checkouts with an empty `cache/` (AppTest).

| Metric | Before | After |
|---|---|---|
| Seed size | 77.3 MB (484 files) | 1.6 MB (20 files) |
| Repository checkout (tracked files) | 77.9 MB | 2.3 MB |
| ZIP (`git archive`) | 57.4 MB | 1.6 MB |
| Catalog loading | — | 6.1 ms |
| Catalog filtering (240 rows; 2,400 rows in the tests < 50 ms) | — | 7.5 ms |
| Cold startup | 2.09 s | 2.15 s |
| Warm rerun (first tab) | 39 ms | 100 ms (Catalog table on the first tab) |
| Tab switch: Catalog / Download | 32 ms | 94 ms |
| Tab switch: Cache | 3,133 ms (241 series) | 846 ms (9 series) |
| Tab switch: Markowitz (empty cache after) | 2,941 ms | 153 ms |
| Cache listing | 1,518 ms (241) | 90 ms (9) |
| Parquet read, one column (EURUSD Close) | 5.5 ms (Snappy) | 8.7 ms (ZSTD-3) |
| Peak traced memory (app run) | 11.9 MB | 11.9 MB |
| HTTP requests at startup / after opening every tab | 0 / 0 | 0 / 0 |
| Daily update (GitHub Actions) | 74.0 s, 241 series | 9.1 s, 9 series |
| Data per downloaded stock | full history | 10 years ≈ 70 KB (≈ 7 KB per instrument-year, ZSTD) |
| Frontier, 20 titles, long-only / short + gross + cost | 0.62 / 0.21 s | 0.62 / 0.22 s |

ZSTD levels on the shipped data (241 series, lossless, Float64 round trip exact):
Snappy 77.2 MB, write 2.3 s, read 0.72 s; ZSTD-3 55.0 MB, 2.9 s, 0.83 s;
ZSTD-6 53.4 MB, 3.8 s, 0.80 s; ZSTD-9 53.3 MB, 6.5 s, 0.81 s → level 3.

## 7. Quantitative equivalence

Same dataset (the full seed of 9fcb86d), 20 titles in USD, EUR and GBp, 2021-12-01 to
2026-11-30, EUR, r_f 2.47%, long-only and short (−20%…100%, gross 150%, borrow cost
1%): expected returns, covariance matrix, the 52 frontier points (weights, return,
volatility), the max-Sharpe portfolio (weights, Sharpe), the capital market line, VaR
and CVaR (historical and parametric, 95%, 10 days) and the KKT residuals are
**identical** before and after (maximum absolute difference 0.0). No tolerance was
changed.

## 8. Migration

* Before the stock histories left `seed/`, the metadata of all 241 shipped series
  were written to `catalog/assets.csv` (no ticker lost; USDEUR=X dropped as the
  inverse of EURUSD=X, still derived by `fx.resolve_rate`).
* Local `cache/` is untouched: downloaded, extended and imported histories and the
  user's names / notes stay (they are now *Downloaded* or *Imported*).
* Saved portfolios load as before (settings, limits, risk-free choice).
* To get back a history that was in the old seed: Catalog → select it (or *Select
  whole index*) → *Download selected* (choose *Full history* for the whole series).
* Git history was not rewritten: old seed files remain in past commits.
