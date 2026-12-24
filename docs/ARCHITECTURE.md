# Architecture

## Layers

| Layer | What it holds | Where | Read when |
|---|---|---|---|
| **Asset catalog** | every known instrument, metadata only (ticker, name, type, index, sector, industry, country, exchange, currency, first date) — 294 instruments; market groups S&P 100, DAX 40, FTSE MIB, FTSE 100 (one multiple-choice filter everywhere: union, empty = all, `catalog.in_groups`) | `catalog/assets.csv`, `data/catalog.py` | Catalog tab, Watchlists, Investment Universe (metadata only) |
| **Shared public histories** | core data shipped read-only, plus every public history downloaded by any user — one physical copy each | `seed/` (core, read-only) + `cache/` (shared) — `data/cache_store.py` | on demand, column-projected Parquet reads |
| **Personal workspace** | which shared histories are in *my* cache, my labels, auto-update preferences, my CSV imports, watchlists, saved portfolios, the status of my Update runs | `users/<space>/` — `data/workspace.py` (resolution, atomic writes, locks), `watchlists.py`, `saved_portfolios.py`, `backup.py` | per user, never shared |
| **Investment universe** | the assets chosen for one optimisation (empty by default) | `st.session_state["mk_assets"]`; reusable as **watchlists** | Markowitz tab |

The three are independent: deleting a history keeps the instrument in the catalog
and in watchlists; a watchlist may list instruments that are not cached; the
optimiser uses only the selected assets that are eligible for the period.

Results are separate again: **saved portfolios** (`users/<space>/portfolios/`,
`saved_portfolios.py`) store weights, parameters and the original results of an
optimisation; they are never rewritten by later data updates.

## Modules

Three folders of code, each with one job; the entry point is in the main folder.

**Pages**: `app/` (Streamlit). A page is imported and run only while it is open.

| Module | What it does |
|---|---|
| [`ohlcv_app.py`](../ohlcv_app.py) | entry point: configuration, housekeeping, the seven tabs |
| [`tab_download.py`](../app/tab_download.py) | Catalog: table of the instruments, downloads, CSV import |
| [`tab_cache.py`](../app/tab_cache.py) | Cache: my histories, updates, export, backup and restore |
| [`tab_watchlists.py`](../app/tab_watchlists.py) | Watchlists |
| [`tab_markowitz.py`](../app/tab_markowitz.py) | Markowitz: universe, estimates, frontier, allocation, risk |
| [`tab_black_litterman.py`](../app/tab_black_litterman.py) | Black-Litterman: market equilibrium, views, portfolio |
| [`tab_saved.py`](../app/tab_saved.py) | Saved portfolios |
| [`tab_readme.py`](../app/tab_readme.py) | README: how each page works, with the formulas |
| [`ui.py`](../app/ui.py), [`table_tools.py`](../app/table_tools.py), [`charts.py`](../app/charts.py) | shared widgets and styles; sort and filters of the tables; charts |
| [`code_refresh.py`](../app/code_refresh.py) | a new version on the server is loaded without a restart |

**Engine**: `engine/` (NumPy, pandas, SciPy, Clarabel). No module here imports Streamlit.

| Module | What it does |
|---|---|
| [`frontier.py`](../engine/frontier.py) | prices to returns in one currency, estimates, frontier, minimum variance, maximum Sharpe |
| [`critical_line.py`](../engine/critical_line.py) | the critical-line algorithm: the whole frontier under box limits, exactly |
| [`constraints.py`](../engine/constraints.py) | weight limits and short selling with Clarabel, with KKT certificates |
| [`covariance.py`](../engine/covariance.py) | sample, Ledoit-Wolf and index-model covariance |
| [`capm.py`](../engine/capm.py), [`capm_settings.py`](../engine/capm_settings.py) | CAPM and blended expected returns; defaults and checks of the settings |
| [`black_litterman.py`](../engine/black_litterman.py), [`black_litterman_settings.py`](../engine/black_litterman_settings.py) | equilibrium returns and posterior; checks of the views |
| [`portfolio_analytics.py`](../engine/portfolio_analytics.py) | risk split, implied correlations, growth and drawdown of a portfolio |
| [`allocation.py`](../engine/allocation.py) | from weights to whole shares, with prices, exchange rates and costs at the end date |
| [`fx.py`](../engine/fx.py), [`rates.py`](../engine/rates.py) | currency conversion date by date; risk-free rates and their conventions |

**Risk reports**, in the main folder. No Streamlit here either.

| Module | What it does |
|---|---|
| [`risk.py`](../risk.py) | VaR and CVaR; risk contributions, market risk, drawdown and currency reports |
| [`risk_model.py`](../risk_model.py), [`decay_calibration.py`](../decay_calibration.py) | portfolio risk report with exponentially weighted VaR, its decay calibrated on the data (not on a page yet) |

**Data and private storage**: `data/`. Code only: the files are in the folders below.

| Module | What it does |
|---|---|
| [`cache_store.py`](../data/cache_store.py) | downloads, Parquet files and their metadata, freshness, locks |
| [`market_update.py`](../data/market_update.py), [`update_schedule.py`](../data/update_schedule.py) | the one path of every update; when the scheduled job must run |
| [`catalog.py`](../data/catalog.py), [`indices.py`](../data/indices.py), [`index_groups.py`](../data/index_groups.py) | the instruments; the shipped indices; my own groups |
| [`shares.py`](../data/shares.py) | market capitalization of stocks (shares × Close) and funds (fund size moved with the price) |
| [`csv_import.py`](../data/csv_import.py) | reading of the user's CSV histories |
| [`workspace.py`](../data/workspace.py) | who the user is and where the private data live: the only place that resolves a private path |
| [`watchlists.py`](../data/watchlists.py), [`saved_portfolios.py`](../data/saved_portfolios.py), [`backup.py`](../data/backup.py) | watchlists; saved portfolios; export and restore of the private data |
| [`app_logging.py`](../data/app_logging.py) | one log line per event, with private data removed |

## Folders

```
app/                pages, with their widgets, tables and charts
engine/             estimates, frontier, constraints, Black-Litterman, currencies and rates
data/               downloads, cache, catalog, private spaces and backups
catalog/            assets.csv (metadata of the instruments), shares.json (shares outstanding
                    and fund sizes, refreshed weekly)
seed/               core data shipped with the app: 13 series, their status, extra_tickers.txt
docs/               guides and pictures
tests/              the test suite: no network, Yahoo Finance and the central banks are faked
tools/              update_seed.py and due.py (scheduled job), build_shares.py (weekly),
                    update_cache.py (local updates), build_seed.py, build_catalog.py
sample_csv/         examples for the CSV import
cache/              shared public histories (ignored by git)
users/<space>/      private: workspace.json, imported/, watchlists/, portfolios/,
                    _update_status.json (ignored by git)
```

## Users, persistence and privacy

**Who is the user** (`workspace.space()`, resolved at every call from the running
Streamlit session — no module global such as `CACHE_DIR` is ever changed per user):

| Case | Space | Lifetime |
|---|---|---|
| `OHLCV_USER_SPACE` set (single-user local install, tests, tools) | that name | as long as the disk |
| signed-in viewer (`st.user`) | `u_` + SHA-256(e-mail)[:16] — the e-mail is never stored | as long as the disk |
| anonymous browser session | `s_` + 24 random hex digits, kept in that session only | deleted 3 days after its last change |
| no Streamlit session (command-line tools) | `local` | as long as the disk |

There is no shared anonymous identity: two anonymous sessions never see each
other's data. Space names are checked against `^[A-Za-z0-9_-]{1,64}$`;
portfolio ids, watchlist ids (random hex), ticker file stems and ZIP members are
checked as well, so no path can be built from user input.

**Storage kinds**

| Kind | What | Where | Survives a restart on Streamlit Community Cloud |
|---|---|---|---|
| Session | selections, filters, widget values, the anonymous token | `st.session_state` | no |
| Shared public | catalog, core data, public price histories (one copy) | `catalog/`, `seed/` (git), `cache/` | `catalog/`, `seed/` yes; `cache/` no |
| Private persistent (local) | workspace, imports, watchlists, portfolios, update status | `users/<space>/` | no (container file system) |

Rules: writes are atomic (temporary file + rename). Every read-modify-write of a
user's private data — workspace.json (cache list, preferences, labels),
watchlists (create, add, rename, duplicate, delete), saved portfolios (save,
import, delete, index), a restore as a whole — runs under **one lock per user**
(`workspace.user_lock()`): an exclusive operating-system advisory lock (`flock`
on POSIX, a byte-range lock on Windows), re-entrant in the owner thread. The
OS releases ownership when the descriptor closes or the process dies. File age
never determines ownership. Empty stable sidecars live in `users/.locks/` (or
the shared cache's `.locks/`); do not remove them while any application process
may be using them. Stop/restart all local processes on upgrading from the old
lock protocol. Locks coordinate processes on the same supported local file
system, not distributed hosts. Reading creates no personal data folder, but
may create an empty lock sidecar. A timeout is reported rather than bypassing
an active lock. A ticker fetch lock is held during the provider request;
workspace locks are held only for local operations, not the network request.
The order is fetch lock (when fetching), user lock (when accessing private
state), then dataset write lock. Restore does not fetch. Cross-workspace
housekeeping skips busy workspaces and conservatively keeps shared files when
membership cannot be read safely.

Private readers use the same user lock as restore; composite operations such
as catalog status, cache overview, return-panel construction and backup export
hold it over their local snapshot. Recovery runs before the next guarded
read or write after an interrupted restore. This isolates those operations
from partial restore writes; it does not freeze all data across independent UI
requests, network operations or shared-market updates.
Saved portfolios are files named by a random id (`pf_` + 12 hex digits) with an
index `_index.json`; names are free text and never become file names. Files of
earlier versions keep their slug as id; a portfolio that an earlier version
stored as `index.json` (the name "index" collided with the index) is moved to an
id of its own the first time the folder is listed (idempotent, nothing deleted). A shared history is
deleted only when no workspace lists it any more; removing an asset from *my*
cache only edits my `workspace.json`. CSV imports are private files
(`users/<space>/imported/`) and are read before the shared copy, only by their
owner. Labels (name, type, currency, country, sector, industry) are per user and set
after loading; the shared metadata
keep the provider's values.

**Streamlit Community Cloud.** Nothing simulates persistence that does not
exist: anonymous data are not kept across restarts, and the app says so.
**Workspace Backup & Restore** (Cache tab) exports a versioned configuration
(JSON) or a ZIP that also holds the CSV imports; public prices are never in a
backup. Restore is **validate → stage → commit**: (1) everything is validated
before writing — schema, version, types, tickers, labels, asset preferences,
watchlist names and tickers, portfolios (finite weights and metrics), Markowitz
settings (currency, dates, finite numbers within the ranges of the inputs, weight
limits min ≤ max), imported histories (readable Parquet, price columns, numeric,
no ±inf, dated index without duplicates, a positive Close), JSON without
NaN/Infinity; ZIP: allow-listed member names only (no `..`, no absolute path),
no symbolic link, no duplicate (also by case) or encrypted member, at most 4,000
files, 300 MB expanded and a 100:1 ratio per large member — and one invalid item
refuses the backup; (2) under the user lock the private folder is copied to
`users/<space>/.restore/` and marked complete; (3) the items are written; on any
error the copy is put back byte for byte, and a restore interrupted by a crash
is rolled back before the next guarded private access (also at app startup
via `backup.recover()`); an incomplete copy is
discarded without touching the data. With *Replace* off nothing existing is
overwritten or deleted (names compared ignoring case: "name (restored)",
"name (restored 2)"…; portfolios "name (2)"…; existing preferences, labels and
CSV imports kept); duplicates inside one backup get unique names in both
modes. The report lists what was restored, renamed, skipped, available on the
server and to download — it never downloads. Backups of earlier versions
(version 1, without labels or imports) still restore.

**Not built: permanent storage for signed-in users.** The private part of a
workspace is a few KB per user (measured in [PERFORMANCE.md](PERFORMANCE.md)), so
Streamlit's OIDC login (`st.login`, already used for `st.user`) plus a small external
store keyed by the `u_…` space would be enough. Only `workspace.folder()`,
`atomic_write` and `locked` would change; shared public histories would stay in
`cache/`, downloaded again on demand.

## Black-Litterman tab

`black_litterman.py` is a pure NumPy estimation layer. `tab_black_litterman.py` is dispatched lazily and uses the existing price panel, rate and constraint controls, solver, risk and allocation. State keys use `bl_` independently of `mk_`. Public historical data remains in the existing cache; fetched capitalization inputs are session-local (never shared). Saved results use the existing private portfolio storage. Saved results store the inputs (`settings.bl_inputs`) so they can be reopened in the form. Method: [BLACK_LITTERMAN.md](BLACK_LITTERMAN.md).

Only the market-implied returns wait for a button. The posterior (`bl_post`) and the frontier (`bl_result`) are kept with a signature of their inputs (`_kept`): a change of a view or a limit computes them again (9 ms for 8 assets, 46 ms for 100), a plain rerun computes nothing.

## Index registry, my index groups, Local CAPM

* `indices.REGISTRY` — one `IndexDef` per shipped index under a **stable id**
  (`sp100`, `dax40`, `ftsemib`, `ftse100`): display name, constituents, region,
  default benchmark (ticker, name, currency, exposure, distribution policy), the
  index level on Yahoo (`alternative`, informational), earlier names (`aliases`)
  and whether the benchmark is a core series. `INDICES`, `LEGACY_GROUPS`,
  `LOCAL_BENCHMARKS`, `LOCAL_BY_ID`, `BENCHMARK_MARKETS` and `core_tickers()` are
  derived from it. Adding an index = its constituents + one `IndexDef`.
* CAPM settings store local benchmarks as `mk_capm_local_<id>`; the positional
  keys of earlier versions (`mk_capm_local_0..3`) are renamed by
  `capm_settings.migrate_settings` in saved portfolios, backups, restored
  settings and the session (a new key already present wins).
* `index_groups` — the one effective-membership resolver: official membership
  (registry) + my groups and memberships (`workspace.json` keys `groups` and
  `members`, private, in the backup). Used by the catalog and cache tables (Index
  column, "(mine)" suffix for user-assigned), the Index filter and the CAPM.
* `capm.resolve_benchmarks` — the one benchmark resolver of the Optimizer tab
  and the engine: override › the asset is itself a configured benchmark (beta 1)
  › its groups' benchmark (one distinct value; conflicts need a choice; a group
  without a benchmark is reported) › an explicit benchmark is required.

## Logging and diagnostics

* `app_logging` — the `portfolio_builder` logger tree: one stderr handler
  (idempotent, thread safe, no propagation to the root logger, so no duplicate
  lines), UTC ISO timestamps, one `event key=value …` line per event, level from
  `PORTFOLIO_LOG_LEVEL` (default INFO). Every line goes through `redact`: e-mail
  addresses, `users/<space>` folders, `u_`/`s_` space ids, absolute paths (the
  file name is kept) and `token=`/`password=`-like values.
* Start (once per process, `_housekeeping`): `app.start`, `storage.summary`
  (INFO: commit, seed, core, available, missing, mismatch, orphans, corrupt,
  rebuilt metadata, stale, duration), `storage.problem` / `storage.missing` /
  `storage.orphan` / `storage.rebuilt_metadata` (WARNING, ERROR for corrupt
  files), `storage.series` (DEBUG, one per series), `app.housekeeping` (DEBUG,
  timings). Every run: `app.run` (DEBUG: imports, housekeeping, backup
  recovery, setup, tab and total ms).
* `cache_store.storage_check` reads the **original** JSON metadata on disk (not
  the copy rebuilt from the Parquet file) and compares it with the Parquet file
  (first/last date, rows); `full=True` also reads the whole file and compares
  columns and last close (the stored digest hashes the frame before it was
  written, so it is compared only when reproducible).
* Downloads: `download.start` / `download.summary` (INFO: counts by outcome,
  rate limits, total and mean ms), `download.timing` (DEBUG: Yahoo calls, history,
  metadata, write, throttle and retry-wait ms), `download.ticker` and
  `download.failed` (DEBUG), `download.rate_limit` (WARNING, also shown in the
  UI while the app waits).

## Automatic updates

* **Core data** — the 13 series of `indices.core_tickers()` (5 exchange rates, 3
  risk-free rates, five benchmark ETFs) plus the symbols listed in
  `seed/extra_tickers.txt` (empty by default). GitHub Actions
  (`.github/workflows/update-data.yml`), every day after
  18:15 and 22:45 Europe/Rome — the European (18:00 Rome) and the New York
  close (cron every 15 minutes, all day, because GitHub serves only some of the
  triggers: about one every three hours when measured, 17–21 December 2026;
  `update_schedule.is_due` runs the first trigger
  at or after each slot, CET or CEST, decided by the dependency-free preflight
  `tools/due.py` before anything is installed; a failed run is retried after an hour
  (`RETRY_AFTER`); concurrency group against overlapping runs; an OS file lock, released
  if the process dies, against a manual run in the same checkout). It updates `seed/` and commits it with
  the status file (ok / partial / failed; each series updated, up to date, stale or
  failed). Independent of Streamlit.
* **Personal assets** — shared histories that at least one workspace lists with
  automatic updates on (Cache tab; on for downloads, never for CSV imports).
  Updated by *Update my cache now* / *Update selected*, or by
  `python tools/update_cache.py` on a computer where `cache/` and `users/` persist
  (schedule it with the system scheduler). On Streamlit Cloud they are **not**
  updated in the background: the app does not present them as automatic there.
* **Inactive assets** — catalog-only instruments are never requested.

Scheduling: a run started before a slot (e.g. by hand in the morning) does not
count for that slot; a failed run is retried after an hour; CET/CEST is handled
by computing the slot in Europe/Rome. Every run writes a status report, also when it
stops on an unexpected error (`failed_status`; the workflow commits it with
`if: always()`). Outcome per series: *Updated* · *Up to date* · *Market closed* (no
session today) · *Awaiting publication* (*Update due* or *No data yet* below) ·
*Stale* · *Failed*; a failed history is shown as *Update failed* until its session
arrives. €STR of day D is published on D+1 (TARGET2 days), SONIA on D+1 (London) but
in the Bank of England's database a few days later: its value of three business days
before is expected from 16:00 London. Weekends and holidays are not flagged as stale.
The holidays known (`cache_store.is_session_day`): New York, London, Frankfurt, Milan,
TARGET.

Is a history up to date? One rule for the app and for the job, `cache_store.behind`:
* *Update due* — only the last session is missing and it closed less than
  `AWAIT_HOURS` (12) ago: the next update brings it;
* *No data yet* — the source was asked for that session (`empty_check` in the
  metadata) and had no price; at most `MISSING_OK` (2) sessions;
* *Stale* — anything older: an update is late, or the source has had nothing for long.

Sessions missing inside a history (`recent_gaps`, last 30 days, only the markets whose
holidays are known) are computed when a history is saved, stored in its metadata
(`gaps`) and shown in the *Missing sessions* column: Yahoo sometimes sends a bar with
no values. They are never filled with invented values. Yahoo may also withdraw a bar
it had sent: when a whole history is downloaded again, the stored sessions it lacks are
kept if they are on the basis of the new prices (`_keep_stored`: same Close around them,
one ratio for Adj Close). A request that failed is never noted as a missing price: it
is repeated, then reported.

Rules for every update: incremental (only missing sessions), today's session only
after its exchange closed (Europe 18:00 Rome, London 17:00 local = 18:00 Rome), weekends and
already-current histories not requested (no artificial observations), re-adjusted
histories (splits / dividends) downloaded again, retries with backoff, Yahoo rate
limit pauses and early stop, no fallback presented as success.

## What the tables remember, and until when

`cache_store.cached_table` keeps a table until `storage_stamp()` changes: a file of the
storage, or `_sessions_due`, the last session due on each calendar (now and
`AWAIT_HOURS` ago). It was the current minute, so every table was built again once a
minute; `test_the_state_of_the_histories_changes_only_with_the_sessions_due` checks,
every 17 minutes over a week with Christmas in it, that the same answer means the same
state of every history. `catalog.to_download` asks once which shared histories are
behind, not once per asset.

## Extension points

- A colour in a chart: write the one of the light theme and add its dark counterpart to
  `charts.DARK`; `show_remembered` changes the colours of the finished drawing. The CSS
  of the page is all in `ui.STYLE`.
- A chart that follows the selected portfolio: `*_chart` (the drawing) and `*_data`
  (its tables) in `charts.py`, shown by `show_remembered`, whose `inputs` must
  identify everything the drawing shows. What is remembered of a result goes under
  `Frontier.tag`, never under `id()`: Python gives the address again.
- A new expected-return or covariance estimator: `capm.py` / `covariance.py`
  return μ or Σ; the solver (`frontier.compute_frontier`, or
  `constraints.compute` with weight limits) only needs (μ, Σ, r_f).
- A new data source: `cache_store._get_data` (one ticker) behind
  `fetch_many` (pacing, retries, per-job errors); keep one Parquet + JSON pair
  per dataset written by `_save_cache` (generation stamp in the footer).
- A new eligibility rule: `frontier._universe_status` (shared by Markowitz and
  Black–Litterman).
- A new UI download: call `cs.fetch_many` (many tickers) or `cs.get_data`
  inside `with cs.own_job():` (one ticker) so counters and errors stay in the
  session.
- A composite read of many datasets: wrap it in `with cs.snapshot():`.

## Coming from an older version

* Before the stock histories left `seed/`, the metadata of all 241 shipped series
  were written to `catalog/assets.csv` (no ticker lost; USDEUR=X dropped as the
  inverse of EURUSD=X, still derived by `fx.resolve_rate`).
* Local `cache/` is untouched: downloaded, extended and imported histories and the
  user's names / notes stay (they are now *Downloaded* or *Imported*).
* Saved portfolios load as before (settings, limits, risk-free choice).
* To get back a history that was in the old seed: Catalog → select it (or *Select
  whole index*) → *Add to my cache* (choose *Full history* for the whole series).
* 2026-12-06 (per-user storage): CSV imports left in the shared `cache/` by older
  versions are moved to `users/local/imported/` (never shown to visitors of a shared
  server). A single-user install that sets `OHLCV_USER_SPACE` gets, once
  (`adopt_legacy_cache`), the histories already in `cache/` as its personal cache
  and a copy of the old `watchlists/` and `portfolios/` (the old files stay). On a
  shared server they are not adopted by anyone: import them in the Watchlists /
  Saved portfolios tabs (the old formats are accepted).
