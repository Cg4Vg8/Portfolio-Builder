# Portfolio Builder — architecture

## 1. Layers

| Layer | What it holds | Where | Read when |
|---|---|---|---|
| **Asset catalog** | every known instrument, metadata only (ticker, name, type, index, sector, industry, country, exchange, currency, first date) — 298 rows; market groups S&P 100, DAX 40, FTSE MIB, FTSE 100 (one multiple-choice filter everywhere: union, empty = all, `catalog.in_groups`) | `catalog/assets.csv`, `catalog.py` | Catalog tab, Watchlists, Investment Universe (metadata only) |
| **Shared public histories** | core data shipped read-only, plus every public history downloaded by any user — one physical copy each | `seed/` (core, read-only) + `cache/` (shared) — `cache_store.py` | on demand, column-projected Parquet reads |
| **Personal workspace** | which shared histories are in *my* cache, my labels, auto-update preferences, my CSV imports, watchlists, saved portfolios, the status of my Update runs | `users/<space>/` — `workspace.py` (resolution, atomic writes, locks), `watchlists.py`, `saved_portfolios.py`, `backup.py` | per user, never shared |
| **Investment universe** | the assets chosen for one optimisation (empty by default) | `st.session_state["mk_assets"]`; reusable as **watchlists** | Markowitz tab |

The three are independent: deleting a history keeps the instrument in the catalog
and in watchlists; a watchlist may list instruments that are not cached; the
optimiser uses only the selected assets that are eligible for the period.

Results are separate again: **saved portfolios** (`users/<space>/portfolios/`,
`saved_portfolios.py`) store weights, parameters and the original results of an
optimisation; they are never rewritten by later data updates.

## 2. Module dependency graph (direct imports)

```
ohlcv_app ─┬─ (housekeeping) ────────── workspace, cache_store; backup (pending restore)
           ├─ tab_download (Catalog) ── catalog, cache_store, csv_import, frontier, fx, indices, ui
           ├─ tab_cache ─────────────── cache_store, market_update, table_tools, saved_portfolios,
           │                            watchlists, indices, backup, ui
           ├─ tab_watchlists ────────── watchlists, catalog, cache_store, market_update, tab_markowitz, ui
           ├─ tab_markowitz ─────────── frontier, constraints, allocation, risk, charts, saved_portfolios,
           │                            catalog, watchlists, indices, fx, cache_store, ui
           ├─ tab_saved ─────────────── saved_portfolios, tab_markowitz, ui
           └─ tab_readme

frontier ── constraints, allocation, fx, rates, cache_store        (quantitative engine)
constraints ── frontier                                             (Clarabel QP + KKT)
catalog ── cache_store, indices          watchlists ── workspace, cache_store
table_tools ── catalog, indices
market_update ── cache_store, indices, workspace      rates ── cache_store
cache_store ── indices, rates, workspace              ui ── cache_store, catalog, watchlists
saved_portfolios ── workspace, cache_store
backup ── workspace, cache_store, saved_portfolios, watchlists
workspace: no project imports (the only place that resolves the user and private paths)
fx, risk, allocation (fx), indices, charts, portfolio_analytics: no project imports
```

Tabs are imported only while open (`ohlcv_app.py`); the engine (`frontier`,
`constraints`, `risk`, `allocation`, `fx`) has no Streamlit dependency.

## 3. Repository structure

```
ohlcv_app.py            entry point: configuration, lazy tab dispatch
code_refresh.py         a new version on the server is loaded without a restart
tab_download.py         Catalog tab (catalog table, typed tickers, CSV list, CSV import)
tab_cache.py            Cache tab        tab_watchlists.py   Watchlists tab
tab_markowitz.py        Markowitz tab    tab_saved.py        Saved portfolios
tab_readme.py           README tab       ui.py               shared widgets (pick, tables)
catalog.py              asset catalog    watchlists.py       watchlist storage
workspace.py            user space resolution, private folders, atomic writes, locks
backup.py               Workspace Backup & Restore (versioned JSON / ZIP, validation)
saved_portfolios.py             saved portfolios (index, versioned JSON exchange format)
cache_store.py          storage, downloads, metadata, fingerprints, freshness
shares.py               market capitalizations of stocks (shares outstanding × Close) and
                        ETFs/funds (fund size moved with the price): shipped catalog/shares.json,
                        or fetched once into the cache metadata; every save of prices stores the
                        market cap at the last Close (market_cap)
market_update.py        the single update/download path (scheduled job and buttons)
frontier.py critical_line.py constraints.py allocation.py risk.py fx.py rates.py   quantitative engine
indices.py              index lists and core tickers
capm.py                 CAPM/hybrid expected-return estimation (lazy)
capm_settings.py        benchmark defaults and saved-settings validation
catalog/assets.csv      catalog metadata (public)
catalog/shares.json     shares outstanding and splits of the catalog stocks, fund sizes of the
                        catalog ETFs, weekly
seed/                   core data (public), 13 series: EURUSD, GBPUSD, GBPEUR, GBPCHF,
                        GBPJPY, ESTR, ^IRX, SONIA and five benchmark ETFs; status file, extra_tickers.txt
update_schedule.py            schedule of the data update (standard library only)
tools/                  update_seed.py and due.py (GitHub Actions), update_cache.py (local),
                        build_seed.py, build_catalog.py, build_shares.py (weekly, GitHub Actions)
cache/                  shared public histories (ignored by git)
users/<space>/          private: workspace.json, imported/, watchlists/, portfolios/,
                        _update_status.json (ignored by git)
```

## 4. Users, persistence and privacy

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
requests, network operations or shared-market updates. No financial formula or
ordinary download algorithm is changed by the synchronization fix.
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

**Simplest future authenticated persistence (not built).** Streamlit's built-in
OIDC login (`st.login`, already used for `st.user`) plus one small external
key-value or object store keyed by the `u_…` space: the private part of a
workspace is a few KB per user (measured below), so a free tier of a managed
Postgres / SQLite-over-HTTP / object storage would hold it. Only
`workspace.folder()` / `atomic_write` / `locked` would change (a storage backend
behind the same three calls); shared public histories stay in `cache/` and are
re-downloaded on demand. Needs the owner's choice of provider and credentials in
Streamlit secrets — not introduced without authorisation.

## 4b. Black-Litterman tab

`black_litterman.py` is a pure NumPy estimation layer. `tab_black_litterman.py` is dispatched lazily and uses the existing price panel, rate and constraint controls, solver, risk and allocation. State keys use `bl_` independently of `mk_`. Public historical data remains in the existing cache; fetched capitalization inputs are session-local (never shared). Saved results use the existing private portfolio storage. Saved results store the inputs (`settings.bl_inputs`) so they can be reopened in the form. Method: `BLACK_LITTERMAN.md`.

Only the market-implied returns wait for a button. The posterior (`bl_post`) and the frontier (`bl_result`) are kept with a signature of their inputs (`_kept`): a change of a view or a limit computes them again (9 ms for 8 assets, 46 ms for 100), a plain rerun computes nothing.

## 4c. Index registry, my index groups, Local CAPM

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

## 4d. Logging and diagnostics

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

## 5. Automatic updates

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
| Frontier, 20 assets, long-only / short + gross + cost | 0.62 / 0.21 s | 0.62 / 0.22 s |

ZSTD levels on the shipped data (241 series, lossless, Float64 round trip exact):
Snappy 77.2 MB, write 2.3 s, read 0.72 s; ZSTD-3 55.0 MB, 2.9 s, 0.83 s;
ZSTD-6 53.4 MB, 3.8 s, 0.80 s; ZSTD-9 53.3 MB, 6.5 s, 0.81 s → level 3.

### 2026-12-06 — per-user isolation (before = e778731, after = this version)

Clean copies, empty `cache/`, same machine (AppTest, fixed core data of 1.64 MB).

| Metric | Before | After |
|---|---|---|
| Cold startup | 1.50 s | 1.33 s |
| Warm rerun | 71 ms | 76 ms |
| Tab: Catalog / Cache / Watchlists | 67 / 1,155 / 94 ms | 68 / 562 / 35 ms |
| Tab: Markowitz / Saved / README | 210 / 54 / 78 ms | 209 / 77 / 94 ms |
| Cache listing (9 series, at that time) | 129 ms | 163 ms |
| Peak traced memory (app run) | 11.9 MB | 12.2 MB |
| HTTP at startup / after every tab | 0 / 0 | 0 / 0 |
| Seed | 1.64 MB, 20 files | 1.64 MB, 20 files |

Isolation cost (200 simulated users, each with 10–59 assets, a watchlist and a
saved portfolio): median private folder 3.4 KB per user (669 KB in all); "is this
shared history used by anyone" 0.7 ms; list of every auto-updated history 55 ms
(scheduled tool only); `cached_tickers()` 0.35 ms; workspace read 67 µs (memo on
modification time); peak traced memory 4.4 MB. Prices are not duplicated per user.

### 2026-12-06 — batch downloads without charts (before = be66181)

One click on *Load* in the Catalog tab (AppTest, fake Yahoo with 10-year
histories: network time excluded). Post-download = everything after saving the
histories (summary, tables, charts).

| Instruments | Before (details always built) | After, details off (default) | After, details on |
|---|---|---|---|
| 1 | 3.28 s total, 3.11 s post, 32.2 MB, 1 chart | 0.25 s, 0.11 s, 1.3 MB, 0 charts | 3.32 s, 3.15 s, 32.2 MB, 1 chart |
| 100 | 87.5 s total, 80.1 s post, 83.1 MB, 100 charts | 7.96 s, 0.19 s, 2.1 MB, 0 charts | 9.48 s, 2.01 s, 20.5 MB, 0 charts (built when opened) |

10 and 50 instruments: CHANGELOG. HTTP: one history download and one info
request per new instrument in every case.

### 2026-12-06 — stability release (before = 2a76765)

One click on *Load* in the Catalog tab (AppTest, fake Yahoo with 10-year
histories, local disk: no network time; "download" = fetch + checks + saving).
Each cell: total / post-download time, peak traced memory, Parquet reads. HTTP:
one history and one info request per instrument in every case, before and after.
231 instruments: before and after run alternately, twice (the totals vary by
±2 s from run to run; the download part is the same code path plus a 0.7 ms
lock per ticker).

| Instruments | Details off, before → after | Details on, before → after |
|---|---|---|
| 1 | 0.29 / 0.11 s, 1.2 MB, 0 → 0.24 / 0.16 s, 1.2 MB, 0 | 3.84 / 3.64 s, 31.6 MB, 2 → 3.41 / 3.33 s, 31.7 MB, 2 (one instrument: shown in full) |
| 10 | 1.23 / 0.13 s, 1.3 MB, 0 → 0.90 / 0.13 s, 1.3 MB, 0 | 1.72 / 0.83 s, 5.6 MB, 20 → 2.60 / 0.59 s, 3.6 MB, 0 |
| 50 | 4.63 / 0.16 s, 1.4 MB, 0 → 4.79 / 0.17 s, 1.4 MB, 0 | 6.10 / 1.59 s, 12.0 MB, 100 → 4.34 / 0.51 s, 3.9 MB, 0 |
| 100 | 9.49 / 0.20 s, 1.6 MB, 0 → 8.94 / 0.17 s, 1.6 MB, 0 | 14.07 / 2.78 s, 20.0 MB, 200 → 16.56 / 2.27 s, 4.3 MB, 0 |
| 231 | 21.8–23.1 / 0.33 s, 1.9 MB, 0 → 19.6–21.1 / 0.31–0.35 s, 1.9 MB, 0 | 23.8–24.8 / 4.5–4.7 s, 40.8 MB, 462 → 21.8–23.0 / 2.1–2.3 s, 5.4 MB, 0 |

With details on, a history is now read only when its panel is opened (the
*Last trading day* table reads the listed histories once, a *Detail* its own);
before, every history was read twice on each rerun. Charts: 0 in every batch
(built when opened). Network figures (Yahoo latency, rate-limit pauses) are not
in these numbers: they add the same time before and after.

### 2026-12-08 — logging, storage check, Local CAPM (before = ed2936a)

Startup, AppTest, no network, shipped seed, empty `cache/`, 5 runs each,
alternated twice (median s): first run 0.98 / 2.73 before vs 1.14 / 1.10
after; rerun 0.030 / 0.066 before vs 0.038 / 0.034 after. The spread between
the two rounds (machine load) is larger than any difference: no measurable
change. `storage_check` on the 13 core series: 113 ms cold, 10 ms warm (memoized
reads); `full=True` 72 ms.

Live Yahoo (this machine, 2026-12-08 00:05 Rome, temporary cache and user
folder; the download code is unchanged apart from counters and log lines):

| Scenario | Time | Yahoo calls | Notes |
|---|---|---|---|
| 10 uncached tickers (9 catalog + ASML.AS), Adj Close & Dividends | 5.85 s | 11 | history 5.05 s, metadata 0.48 s (custom ticker only), writes 0.22 s |
| same 10 again (warm) | 1.29 s | 5 | 5 euro-area tickers re-checked: Yahoo had not published 7 Dec yet |
| 5 tickers 3 sessions behind (incremental) | 0.77 s | 3 | 3 updated; 2 within the recheck pause of the warm run |
| invalid ticker | 0.87 s | 1 | not_found, no retry |
| 5 benchmark ETFs, empty cache | 1.29 s | 5 | |
| metadata of a custom ticker | 0.42 s | | |

No rate limit was provoked live (it would hammer Yahoo); the retry, the log line
and the UI status are covered by a test with a simulated 429.

### 2026-12-08 — download pacing and Markowitz speed (before = 423f1e4)

Live Yahoo, temporary cache, 100 catalog stocks, 10 years with Adj Close &
Dividends, one call per ticker (catalog metadata hints): 0.25 s pacing and 4
workers 27.2 s; 0.15 s and 6 workers 16.9 s (other 100 tickers; 40 tickers 10.6
s, 100 more 17.3 s at 0.12 s). No 429 in any run. Constants:
`cache_store.YAHOO_MIN_INTERVAL`, `DOWNLOAD_WORKERS`.

A download asks Yahoo for prices only: catalog tickers take their metadata
from the catalog (also a single ticker, since 2026-12-12) and shares
outstanding never come with a download (`shares.py`). Fresh stock, live Yahoo:
about 0.6 s instead of about 2 s (prices 0.6 s + info 0.6 s + shares 0.8 s).

Markowitz, local cache, 5 years, EUR (eligibility table + panel + frontier with
r_f; fresh process, imports warmed):

| Assets | Before | After |
|---|---|---|
| 50 | 1.57 s | 0.80 s |
| 100 | 3.35 s | 1.26 s |
| 200 | 7.10 s | 2.67 s |

Where the time went and what changed: the GMV by SLSQP (1.4 s at 100 assets)
→ exact active set (KKT) from the unconstrained GMV, SLSQP only as fallback;
an FX path resolved per asset (twice: eligibility and conversion) → once per
currency; each Parquet file read twice (index, then column) → the column the
panel uses, once; `pd.read_parquet` → `ParquetFile.read` (2.4× faster on one
small file, identical frame); `pd.to_datetime` on metadata strings →
`pd.Timestamp`; the layer of each dataset probed ~6 times per asset →
once per calculation (`cache_store.snapshot`).

### 2026-12-22 — charts drawn once per result (before = 51d3bed)

40 assets, 10 years, real cache, AppTest; before and after run alternately, four
times, medians. "Results block": the fragment the browser reruns when the target
moves (`tab_markowitz._results`), without the rest of the page.

| Results block | Before | After |
|---|---|---|
| Move the target | 344 ms | 76 ms |
| Move the target, out-of-sample check open | 406 ms | 146 ms |
| Move the target, analytics open | 708 ms | 152 ms |
| Change the VaR confidence | 113 ms | 74 ms |
| First display after a calculation | 417 ms | 287 ms |

In the browser, from Enter to the last change of the page (78 assets, medians of 5
moves): frontier chart 427 → 216 ms, VaR chart 705 → 351 ms.

Where the time went: Altair builds and validates a chart in tens to hundreds of
milliseconds, and did so at every move. A chart is now a drawing on tables it knows
by name, remembered per result (`charts.show_remembered`; the risk split is drawn
again when the order of the assets by risk changes), plus the tables of the selected
portfolio. Checked against the previous version on 116 charts sent by the
server and, in a real browser, on every chart in 12 states of the page (lending,
borrowing, zero volatility, back to the optimum, log scale, zoom, another
universe): the same elements.

First page of a new server process: 2.83 → 2.90 s (medians of 8), because it now
loads the holiday calendars (`rates`), once. First opening of the Markowitz tab: 480
→ 469 ms. The other pages: no difference beyond the spread between the rounds.

### What the tables remember, and until when

`cache_store.cached_table` keeps a table until `storage_stamp()` changes: a file of the
storage, or `_sessions_due`, the last session due on each calendar (now and
`AWAIT_HOURS` ago). It was the current minute, so every table was built again once a
minute; `test_the_state_of_the_histories_changes_only_with_the_sessions_due` checks,
every 17 minutes over a week with Christmas in it, that the same answer means the same
state of every history. `catalog.to_download` asks once which shared histories are
behind, not once per asset.

### Extension points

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

## 7. Quantitative equivalence

Same dataset (the full seed of 9fcb86d), 20 assets in USD, EUR and GBp, 2021-12-01 to
2026-11-30, EUR, r_f 2.47%, long-only and short (−20%…100%, gross 150%, borrow cost
1%): expected returns, covariance matrix, the 52 frontier points (weights, return,
volatility), the max-Sharpe portfolio (weights, Sharpe), the capital market line, VaR
and CVaR (historical and parametric, 95%, 10 days) and the KKT residuals are
**identical** before and after (maximum absolute difference 0.0). No tolerance was
changed.

Repeated on 2026-12-06 (e778731 vs this version, same dataset and settings): μ, Σ,
the 52 + 52 frontier points, max-Sharpe, CML, VaR / CVaR and KKT residuals
**identical** (maximum absolute difference 0.0).

## 8. Migration

* Before the stock histories left `seed/`, the metadata of all 241 shipped series
  were written to `catalog/assets.csv` (no ticker lost; USDEUR=X dropped as the
  inverse of EURUSD=X, still derived by `fx.resolve_rate`).
* Local `cache/` is untouched: downloaded, extended and imported histories and the
  user's names / notes stay (they are now *Downloaded* or *Imported*).
* Saved portfolios load as before (settings, limits, risk-free choice).
* To get back a history that was in the old seed: Catalog → select it (or *Select
  whole index*) → *Add to my cache* (choose *Full history* for the whole series).
* Git history was not rewritten: old seed files remain in past commits.
* 2026-12-06 (per-user storage): CSV imports left in the shared `cache/` by older
  versions are moved to `users/local/imported/` (never shown to visitors of a shared
  server). A single-user install that sets `OHLCV_USER_SPACE` gets, once
  (`adopt_legacy_cache`), the histories already in `cache/` as its personal cache
  and a copy of the old `watchlists/` and `portfolios/` (the old files stay). On a
  shared server they are not adopted by anyone: import them in the Watchlists /
  Saved portfolios tabs (the old formats are accepted).
