# Optional Markowitz shrinkage estimators

Historical sample covariance and raw CAPM beta remain defaults. The options
are independent and available only in Markowitz; Black–Litterman is unchanged.
Neither changes the common adjusted-return panel, the constraints, or solver.

## Ledoit–Wolf covariance (scaled identity)

For centered daily returns Y with T rows and n assets, let S = Y'Y/T,
m = trace(S)/n and F = m I. The estimator is 252 [(1-d) S + d F].
The estimated intensity d = clip(b/a, 0, 1), where
b = sum_t ||y_t y_t' - S||_F^2 / T^2 and a = ||S-F||_F^2.
If a is zero, use d=0 (the two matrices coincide). This uses the conventional
MLE denominator T, not T-1 used by the existing historical estimator.
The implementation uses row norms to compute b without a T*n*n tensor.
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

References: Ledoit and Wolf (2004), *A well-conditioned estimator for
large-dimensional covariance matrices*, Journal of Multivariate Analysis 88,
365–411, doi:10.1016/S0047-259X(03)00096-4. Blume (1975), *Betas and their
regression tendencies*, Journal of Finance 30, 785–795.
