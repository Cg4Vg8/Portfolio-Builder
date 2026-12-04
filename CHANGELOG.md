# Changelog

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
