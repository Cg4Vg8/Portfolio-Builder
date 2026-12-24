# Covariance estimators and adjusted beta

Markowitz starts from the historical sample covariance and the raw CAPM beta,
Black–Litterman from the Ledoit–Wolf covariance. The covariance
options (historical sample, Ledoit–Wolf, index model global or local) are
available in Markowitz and Black–Litterman (Σ of the prior and of the
posterior); adjusted beta only in Markowitz. Code: `engine/covariance.py`. None changes the common
adjusted-return panel or the constraints. Every estimator works on the returns
chosen by *Covariance returns* (daily ×252 or weekly ×52, see `engine/frontier.py`
§2b: Automatic = weekly when the assets close at different times). Weekly returns
use completed weeks only: the current one counts once Friday has a price or is over.

## Ledoit–Wolf covariance (scaled identity)

For centered daily returns Y with T rows and n assets, let S = Y'Y/T,
m = trace(S)/n and F = m I. The estimator is 252 [(1-d) S + d F].
The estimated intensity d = clip(b/a, 0, 1), where
b = sum_t ||y_t y_t' - S||_F^2 / T^2 and a = ||S-F||_F^2.
If a is zero, use d=0 (the two matrices coincide). This uses the conventional
MLE denominator T, not the T-1 of the historical sample estimator.
The implementation uses row norms to compute b without a T × n × n tensor.
The intensity is estimated, not a user-chosen parameter. A positive intensity
and positive average variance imply positive definiteness; no artificial
variance floor is applied. Shrinkage reduces estimation variance but introduces
bias, particularly when assets have heterogeneous volatilities. It is not a
promise of better realised performance. All portfolio optimization risk metrics
use the selected covariance; both historical and parametric VaR/CVaR remain
based on the historical portfolio return series, not the selected covariance.

## Adjusted beta

beta_used = (1-gamma) beta_raw + gamma, with target beta=1 and gamma in [0,1].
Default gamma when enabled is 1/3 (Blume-style heuristic, not a fitted Blume
regression). CAPM expected return uses beta_used; Hybrid blends that result with
the unchanged historical expected return. Diagnostics show both raw and used
beta. For raw beta 1.5, gamma=1/3, risk-free 3%, ERP 6%, adjusted beta=1.3333
and expected return=11% instead of 12%. The adjustment also applies to negative
betas and is optional because the target may be inappropriate for some assets.

Settings are saved with portfolios and backups; older saved settings restore
the original defaults. The historical comparison uses the same selected
covariance as the CAPM result, isolating the expected-return estimator.

## Index model (global, local)

Sharpe's single-index model as in Benninga & Mofkadi, *Financial Modeling*
(5th ed., MIT Press 2022), §12.5: r_i = α_i + β_i r_m + ε_i with residuals
uncorrelated across assets, so

    σ_ij = β_i β_j σ_m²   (i ≠ j),     σ_ii = s_i²  (the sample variance),

with β_i the OLS slope of the asset on the index (the book's SIM_VarCov).

* Global: every asset on one index, MSCI ACWI (ACWI by default, USD).
* Local: each asset on the index of its own market — the benchmark of its
  index group, resolved exactly as the local CAPM does (S&P 500 proxy for the
  S&P 100, DAX, FTSE MIB, FTSE 100, or your groups' benchmarks). An asset
  outside every group, or whose groups disagree, uses the global index (a
  note says so). Off the diagonal σ_ij = β_i β_j cov(r_m(i), r_m(j)): two
  assets of different markets covary through their indices (a multi-index
  model; within one market it is the single-index model).

The matrix is B C Bᵀ plus the residual variances s_i² − β_i² var(r_m(i)) ≥ 0,
hence positive semidefinite. Index prices come from the cache (the default
indices ship with the app), are converted to the analysis currency, and are
paired with the assets on the same dates (a date without an index price is
dropped; fewer than 90% of the dates: refused). The return frequency follows
*Covariance returns* (Automatic also looks at where the indices close).

Earlier versions offered Ledoit–Wolf targets with constant correlation and
single index: saved settings that use them load as Ledoit–Wolf.

References: Ledoit and Wolf (2004), *A well-conditioned estimator for
large-dimensional covariance matrices*, Journal of Multivariate Analysis 88,
365–411, doi:10.1016/S0047-259X(03)00096-4. Blume (1975), *Betas and their
regression tendencies*, Journal of Finance 30, 785–795. Sharpe (1963), *A
simplified model for portfolio analysis*, Management Science 9, 277–293.
