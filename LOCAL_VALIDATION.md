# Black-Litterman — validation

The candidate patch (built on `1e61742` without the pinned dependencies) was
applied and validated in the project's pinned environment (Streamlit, PyArrow,
Clarabel, Altair installed), then released.

## Checked

- Full test suite, including AppTests of the new tab (fake Yahoo, no network):
  both methods, prior and portfolio, save, reopening a saved result with its
  settings and views, Workspace Backup & Restore round trip, Markowitz tab
  unaffected; FX overflow and restore collision cases (also with a real ZIP).
- Engine: the worked examples of `BLACK_LITTERMAN.md` (λ, implied returns,
  textbook 100% / 50%, tangency weights, Bayesian Ω and posterior) and an
  independent implementation of the Bayesian posterior agree.
- Streamlit Community Cloud and GitHub Actions after the push (see CHANGELOG).

## Fixed during validation

- The title of saved Markowitz results had become "Markowitz · …"; it is
  unchanged again, "Black-Litterman · …" is shown only for BL results.
- Opening a saved BL result transferred the universe only: the inputs are now
  saved (`settings.bl_inputs`) and put back in the form with the reference
  weights, capitalizations and views.

## Not implemented (limits)

- Manual Ω in the interface (supported by `black_litterman.bayesian`).
- Editable constraints for the historical Max Sharpe / GMV references (they use
  the default long-only bounds); group views are typed as comma-separated
  tickers.
- Capitalizations are current values from Yahoo, kept in the session only (no
  point-in-time history); issuer identity (ADR, share classes) is checked only
  as duplicate issuer names entered by the user.
- The unsaved BL form is not part of a workspace backup (saved BL portfolios
  are).
- Live Yahoo capitalizations and the mobile layout: see the follow-up below.


## Stability follow-up (patch on 66ae3a0) — validated and released

The patch fixes live lock ownership (OS locks, no age-based stealing), BL
import/form validation, persistence of the requested objective, capitalization
FX dependencies and private reads during a restore. The BL engine, the Markowitz
formulas, catalog/seed and the download algorithm are unchanged; a contended
ticker fetch now times out explicitly. Stable empty sidecars stay in `.locks/`
(not user data). All application processes must be restarted when upgrading.

Checked in the pinned environment (Windows, Streamlit/PyArrow/yfinance/Clarabel):

- Full suite: 560 passed (43 + 2 new lock cases in `test_bl_stability.py`, the
  objective-restore AppTests for target return, target volatility and CML, two
  new AppTests: the prior becomes outdated when a cached FX rate is rewritten
  and when the weights of the saved reference portfolio change).
- Lock ownership and concurrency: concurrent watchlist/preference writers, live
  lock not stolen, dead process releases it, fetch timeout, readers wait for a
  restore; Backup & Restore round trip and rejection of invalid BL files before
  any write.
- Markowitz: every number of a deterministic synthetic case identical to the
  pre-patch baseline.
- Real Yahoo capitalizations: AAPL, MSFT (USD), ENI.MI (EUR) fetched; VOD.L
  (GBp quote) and SPY (ETF) correctly left to manual input.
- Local app restarted; desktop and mobile (375 px) layout of the tabs, no
  server errors. Streamlit Cloud rebooted after the push.

Fixed during validation: on Windows `Path.resolve()` can return the
extended-length (`\\?\`) form of a path while a folder on it is being created,
so two threads could get two different lock sidecars for the same workspace
(no mutual exclusion; concurrent updates were lost). `lock_file` now uses a
disk-independent canonical path; a regression test covers it.

Limits: the earlier BL limits above remain (this is a bugfix, not a feature
expansion). OS locks coordinate one filesystem, not several hosts. The read
guards isolate local operations from partial restores, not every separate UI
request or a concurrent public market update. The BL form with live data was not
exercised on a mobile browser (only the layout).

## 2026-12-08 — dependencies, logging, storage check, Local CAPM, index groups, exports

Checked locally (Windows, Python 3.13, `.venv-local`):

- `pip check`: no broken requirements with `pyarrow==24.0.0`; the 13 seed
  Parquet files read with it.
- Full pytest suite (fake Yahoo, no network): 688 passed (654 before; 34 new
  tests). ruff: no new finding compared with ed2936a.
- New tests: `tests/test_local_capm_groups.py` (resolver priorities, MIBA.MI
  self-assignment end to end in the Markowitz tab with beta = 1, conflicts,
  custom groups, registry, legacy key migration in saved portfolios / backups /
  restore, private groups and memberships, backup round trip, exports without
  Close fallback, Repair Adj Close, invalidation) and
  `tests/test_logging_storage.py` (levels, single handler, UTC, redaction,
  storage check with mismatch / rebuilt / corrupt / orphan / missing files,
  content check in full mode, download counters, rate-limit line and UI status,
  batch summary, workflow and manifest hygiene).
- Startup and live download measurements: ARCHITECTURE.md § 6 (2026-12-08).

Found and fixed during validation: the stored digest hashes the frame before it
is written, so recomputing it from the Parquet file differs for series written
with another index resolution (10 of 13 seed files): the full check now compares
the content (columns, last close) and reports the digest only when reproducible.

Decision kept: labels and index memberships are edited only after loading (the
earlier "edit before loading" editors stay removed, as requested).
