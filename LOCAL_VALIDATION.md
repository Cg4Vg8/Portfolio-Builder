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
- Not checked against live Yahoo capitalizations or with a browser on mobile.
