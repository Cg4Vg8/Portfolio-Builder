# CAPM update — validation

Base: commit `17da731`. The candidate patch was applied unchanged, then the data
preparation and the release checks below were run in the pinned environment
(Windows, Streamlit, PyArrow, yfinance, Clarabel) with live Yahoo Finance access.

## Data

- `python tools/complete_capm_data.py`: ACWI seed pair written from real Yahoo
  data (4,703 sessions, 2008-03-28 .. 2026-12-04, adjusted prices finite and
  positive, USD ETF, ZSTD Parquet). seed/ holds the 9 core series.
- FTSE 100: 46 of the 50 new rows verified by the script. ALW.L, BBOX.L, FCIT.L
  and PCT.L (investment trusts / REIT) have no Yahoo company profile: Yahoo
  confirms symbol, name, GBp currency, equity type and first date; country
  United Kingdom (UK-incorporated) and industry (Asset Management, REIT -
  Industrial) were completed. III.L and SMT.L (existing rows) had no
  sector/industry: Financial Services / Asset Management.
- All 100 FTSE rows re-checked on Yahoo: exact symbol, currency, first date and
  equity type match the catalog (0 mismatches); no duplicate ticker; the list
  equals the published constituents after the 1 October 2026 review (Wikipedia
  table, the membership baseline cited in CAPM.md). Catalog: 290 rows.
- Benchmarks through the app's own download: ACWI (USD, from 2008-03-28), OEF
  (USD, 2000-10-27), EXS1.DE (EUR, 2008-01-02), IMIB.MI (EUR, 2008-01-02), ISF.L
  (GBp, 2009-01-02); adjusted prices complete and positive. Yahoo returns one
  dividend-only IMIB.MI row without prices (2025-11-13): the download drops it.
- Scheduled update: ACWI is in `indices.core_tickers()`, hence in every
  `market_update` run (16:00 Europe/Rome, unchanged workflow).

## Fixed during validation

- A user's earlier private import named ACWI would have been hidden by the new
  core series (and skipped by a backup restore). It is now renamed `ACWI-CSV`
  with the user's labels, watchlists and saved portfolios that used it, on the
  first page load (idempotent, crash-safe); a backup holding such an import
  restores it as `ACWI-CSV` with its references. Tests:
  `tests/test_core_import_migration.py`; `test_storage_layers` now checks that
  the file is kept under the alias and the core series untouched.

## Tests and checks

- Full suite: all tests pass, including new AppTests (`tests/test_capm_tab.py`):
  Historical default never requests a benchmark, CAPM selection downloads
  nothing until "Fetch benchmark histories", CAPM μ = r_f + β·ERP, save of the
  estimator settings, Hybrid at 0% / 100% equals historical / CAPM.
- Markowitz with the Historical default: every number of a deterministic
  synthetic case identical to the pre-patch baseline.
- Browser (local, real Yahoo data): CAPM on AAPL, MSFT, ENI.MI, AZN.L and ACWI in
  EUR; ACWI β = 1 and expected return r_f + 5%; desktop and mobile layout.

## Limits

- FTSE membership as of 1 October 2026; the December review (effective
  21 December 2026) is not applied.
- Catalog country/sector follow Yahoo's profile (e.g. PSH.L "United States",
  HSX.L "Bermuda"): descriptive labels, not legal domicile.
- CAPM limits as in CAPM.md (proxy ETFs, current data, no point-in-time archive).
