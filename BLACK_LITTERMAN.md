# Black–Litterman: method and implementation notes

This module estimates expected returns from a reference portfolio and optional investor views, then passes the estimates to the existing mean–variance optimizer. It is an educational model, not an assurance of investment performance.

## Default workflow

1. Select the assets, sample period and analysis currency. The reference weights are each asset's capitalization in the analysis currency divided by the total capitalization of the selected universe. The market cap editor shows the source and lets you supply a missing value.
2. Enter market risk aversion δ (default 2.5). The equilibrium excess returns are π = δΣw. Adding the annual arithmetic risk-free rate gives the total returns displayed in the table.
3. Enter optional views and prior uncertainty τ (default 0.05). An absolute view specifies an asset's annual total return. A relative view specifies the annual return of the first asset minus the annual return of the second, in percentage points.
4. Calculate the posterior and select an optimization objective. The results show the change in expected returns and weights from the reference.

Each view has a standard error in percentage points. For example, an 8% absolute view with a 3-point standard error enters Q in total-return units and sets the diagonal of Ω to 0.03². View errors are assumed independent. Ω is fixed when τ changes, so a higher τ generally shifts the blend toward the views. Historical covariance is the default risk input. The optional posterior predictive covariance adds uncertainty about the posterior mean.

## Units and prior

The calculation uses decimal units. Historical means are annualized from daily simple returns. Covariance is annualized from the configured daily or weekly frequency. The risk-free input uses the existing effective-to-arithmetic conversion. An expected return entered as a percentage is an annual **arithmetic** expected return, not a CAGR. A view is also expressed in the analysis currency.

Given a covariance matrix Σ and a nonnegative reference vector w summing to one, the prior total-return vector is μ₀ = r_f 1 + λΣw. Four positive-λ calibrations are available:

- Reference expected return: λ = (E[R_ref] − r_f)/(wᵀΣw).
- Manual λ.
- External benchmark: λ = (E[R_b] − r_f)/Var(R_b). The default IUSQ.DE (accumulating MSCI ACWI UCITS ETF) is an ETF proxy, not the official MSCI index or a mandatory holding. Its price history is converted to the portfolio currency. This method does not force the reference portfolio's implied return to equal the external benchmark's return.
- Anchor asset: λ = (E[R_i] − r_f)/(Σw)_i. This is the alternative calibration discussed in section 15.6.

Market capitalization, historical Maximum Sharpe, historical GMV, equal weights, saved weights and custom weights are distinct reference choices. Market-cap weights within a selected subset are not the global market. Historical Maximum Sharpe and GMV are hypothetical references. If the historical tangency solution is unconstrained, regular and has positive excess return, calibration using its own historical return can reconstruct the original historical return vector; this is not a robust alternative estimator by itself. With binding constraints this identity need not hold.

The current UI uses long-only default constraints for calculated reference portfolios. **Market capitalizations are taken at the end date of the sample**, the date of the equilibrium the reverse optimization assumes: for each stock, cap = shares outstanding of the last report on or before the end date × the stored Close of that date, in the quote currency (pence and other minor units converted to the major unit), then converted to the analysis currency at the exchange rate of the end date. The shares outstanding (Yahoo, as reported at each date, and the stock splits) of every catalog stock ship with the app in `catalog/shares.json`, rebuilt weekly by GitHub Actions; another stock gets them once with its first download, stored in its cache metadata, which then takes precedence (*Fetch / refresh market capitalizations* downloads them again). Every save of a stock's prices also stores its market capitalization at the last Close in the cache (shown in the Cache tab). Downloads never ask for them. Yahoo reports each date's count as it was, while the stored Close is restated for the splits up to its last date, so the count is multiplied by the ratios of the splits after its date and up to that last date. Isolated provider spikes (beyond ×1.5 of the neighbouring reports) are ignored, and a count within 2% of the previous one kept is dropped unless that one is a quarter old (capitalizations within 2%); a report older than a year before the end date is not used. ETFs and funds: the last fund size (Yahoo total assets, justETF where Yahoo has none; shipped for catalog ETFs, fetched with the first download or update otherwise and renewed once a quarter old) **retrieved on or before the end date**, moved with the price from its date (the provider's reference date if given, else the retrieval date) to the last Close on or before the end date, flows ignored, and not used more than a year from its date. The price ratio is taken in the fund currency: a quote in another currency is converted at the cached exchange rate of each of the two days (carried forward at most 7 days); without that rate, or with an unknown currency, the row is manual and shows why. Imports and titles without data need a manual value (as of the end date); *Fetch missing market capitalizations* asks Yahoo, in parallel, only for the titles without a value and, only for an end date of today, falls back to Yahoo's current market cap (as-of date unknown). The same rule refuses a current Yahoo market cap at any earlier end date, also in a saved analysis reopened later. The Close used may precede the end date by up to 7 days (weekends, holidays). The Cache tab shows the capitalization at the last Close and may move a size retrieved a few days later back with the prices. Confirm issuer identity; duplicate issuers are refused. Name matching alone cannot identify every ADR or share class (an ADR's count is in ADS equivalents): users must verify economic exposures.

## Textbook formulation

Benninga and Mofkadi, chapter 15, sections 15.4–15.5 (printed pp. 413–426), first infer expected returns from the assumption that reference weights are efficient. They then adjust those returns using analyst opinions and covariance-based propagation. The tracking matrix is T_ij = Σ_ij / Σ_jj. For additive shocks d, μ_op = μ₀ + Td. For simultaneous exact targets on index set V, solve T_VV d_V = q_V − μ₀,V, setting other shocks to zero. This second variant explicitly enforces the joint targets; the additive code illustration in the book is not guaranteed to do so. The implementation uses the equivalent symmetric covariance system. Global confidence γ is applied to returns: μ_final = μ₀ + γ(μ_op − μ₀). This follows the R example on p. 426. Blending normalized portfolio weights directly, also discussed in the text, is not generally equivalent to blending expected returns and reoptimizing, especially with constraints. Historical covariance is unchanged. No τ or Ω is used in this mode.

## Bayesian formulation (distinct extension)

P encodes views (absolute, relative or relative groups); total-return targets q are converted to excess-return targets Q = q − r_f P1. Π = μ₀ − r_f 1, C = τΣ. With independent view errors and individual confidence c_i, Ω_ii = (1−c_i)/c_i × p_i C p_iᵀ: the closed-form mapping of a confidence to a view variance described by Walters (the same one used, for instance, by PyPortfolioOpt). It is not Idzorek's original procedure, which calibrates each Ω_ii numerically so that the weight tilt of the view equals c_i times the tilt at 100% confidence; the two coincide only in special cases. A zero-confidence row is removed; a 100% row has zero noise variance and must be jointly consistent. A rank-deficient compatible system is solved on its supported eigenspace; contradictory exact views are rejected. A manual Ω is supported by the mathematical API, not yet by the UI. Confidence is not a probability that the view comes true.

A = PCPᵀ + Ω; μ_final = μ₀ + CPᵀ solve(A, Q − PΠ). The posterior uncertainty of the mean is M = C − CPᵀ solve(A, PC). The optional predictive covariance is Σ + M; M alone is not asset-return covariance. With no views, μ_final = μ₀, M = τΣ. When Ω scales with τ, τ cancels in the posterior mean but not the predictive covariance. The default uses historical covariance.

## Original worked examples

Take two hypothetical assets with w = (0.6, 0.4), Σ = [[0.04, 0.01], [0.01, 0.09]], r_f = 2% (arithmetic), and E[R_ref] = 9%. Portfolio variance is 0.0336, λ = 2.08333333, and implied total returns are (7.833333%, 10.75%).

**Textbook.** A view of 12% on asset A has deviation 4.166667 pp; the tracking coefficient from A to B is 0.25. Fully adjusted returns: (12%, 11.791667%). At 50% global confidence: (9.916667%, 11.270833%). With the 50%-confidence returns, the regular tangency solution with historical covariance and no binding bounds is (68%, 32%); with the fully adjusted returns it is (73.333%, 26.667%).

**Bayesian.** Use P = [1, −1], Q = 3% (a relative view), τ = 0.05, c = 60%. Ω = 0.003666667, adjusted total returns = (8.801515%, 8.168182%). With historical covariance and the same unconstrained tangency conditions, weights are approximately (75.490909%, 24.509091%). These values are hypothetical and are not forecasts.

## Optimization and risk

The existing solver computes the efficient frontier, GMV, tangency, targets and applicable CML allocations using the chosen expected returns and covariance. The final constraints are independent of the reference. Historical VaR/CVaR is calculated from the original return panel and the chosen weights (including the existing short cost and insolvency conventions), not from the posterior expected returns. Frontiers constructed from different estimates are not observed performance comparisons.

## Saved results and data dependencies

Saved BL records are validated before import/restore and before loading their
form (including finite inputs, dimensions, reference weights, view indices,
confidence, covariance and objective parameters). The requested target return,
target volatility or risky CML allocation is saved in decimal units separately
from the realized optimization metrics. When recalculating, the target is
seeded into the appropriate widget. A legacy record without its requested
target requires an explicit new choice; an infeasible saved target is not
silently clipped. Exact numerical reproduction still depends on the data,
reference and solver used. Capitalization currency conversions participate in
prior data fingerprints even when their currencies differ from quote currencies.
A change in a saved reference portfolio's weights also invalidates the prior.

## References

- Simon Benninga and Tal Mofkadi, *Financial Modeling*, fifth edition, MIT Press, 2021 (chapter 15, pp. 405–434; see especially 15.4–15.6). The book also discusses portfolio means and covariance, efficient frontiers and VaR in chapters 10–12 and 25.
- Fischer Black and Robert Litterman, “Global Portfolio Optimization,” *Financial Analysts Journal*, 48(5), 1992.
- Jay Walters, “The Black-Litterman Model in Detail,” 2014 (SSRN 1314585): the closed-form confidence mapping Ω_ii = (1−c_i)/c_i × p_i τΣ p_iᵀ used here.
- Thomas M. Idzorek, “A Step-by-Step Guide to the Black-Litterman Model,” 2007 (the original, iterative confidence calibration — not implemented).
