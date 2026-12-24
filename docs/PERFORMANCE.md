# Performance

Every change made for speed was measured before and after, on one computer: compare the
columns, not the absolute times.

## 2026-12-05 — catalog first, histories on demand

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

## 2026-12-06 — per-user isolation (before = e778731, after = this version)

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

## 2026-12-06 — batch downloads without charts (before = be66181)

One click on *Load* in the Catalog tab (AppTest, fake Yahoo with 10-year
histories: network time excluded). Post-download = everything after saving the
histories (summary, tables, charts).

| Instruments | Before (details always built) | After, details off (default) | After, details on |
|---|---|---|---|
| 1 | 3.28 s total, 3.11 s post, 32.2 MB, 1 chart | 0.25 s, 0.11 s, 1.3 MB, 0 charts | 3.32 s, 3.15 s, 32.2 MB, 1 chart |
| 100 | 87.5 s total, 80.1 s post, 83.1 MB, 100 charts | 7.96 s, 0.19 s, 2.1 MB, 0 charts | 9.48 s, 2.01 s, 20.5 MB, 0 charts (built when opened) |

10 and 50 instruments: CHANGELOG. HTTP: one history download and one info
request per new instrument in every case.

## 2026-12-06 — stability release (before = 2a76765)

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

## 2026-12-08 — logging, storage check, Local CAPM (before = ed2936a)

Startup, AppTest, no network, shipped seed, empty `cache/`, 5 runs each,
alternated twice (median s): first run 0.98 / 2.73 before vs 1.14 / 1.10
after; rerun 0.030 / 0.066 before vs 0.038 / 0.034 after. The spread between
the two rounds (machine load) is larger than any difference: no measurable
change. `storage_check` on the 13 core series: 113 ms cold, 10 ms warm (memoized
reads); `full=True` 72 ms.

Live Yahoo (2026-12-08 00:05 Rome, temporary cache and user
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

## 2026-12-08 — download pacing and Markowitz speed (before = 423f1e4)

Live Yahoo, temporary cache, 100 catalog stocks, 10 years with Adj Close &
Dividends, one call per ticker (catalog metadata hints): 0.25 s pacing and 4
workers 27.2 s; 0.15 s and 6 workers 16.9 s (other 100 tickers; 40 tickers 10.6
s, 100 more 17.3 s at 0.12 s). No 429 in any run. Constants:
`cache_store.YAHOO_MIN_INTERVAL`, `DOWNLOAD_WORKERS`.

A download asks Yahoo for prices only: catalog tickers take their metadata
from the catalog (also a single ticker, since 2026-12-12) and shares
outstanding never come with a download (`data/shares.py`). Fresh stock, live Yahoo:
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

## 2026-12-22 — charts drawn once per result (before = 51d3bed)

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

## The numbers did not change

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
