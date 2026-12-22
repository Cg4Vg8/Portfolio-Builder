# Expected returns in Markowitz

The existing optimizer takes an annual expected return vector and historical
sample covariance matrix by default. Optional Ledoit–Wolf covariance and adjusted beta are documented in COVARIANCE.md. Historical arithmetic mean (252 times daily mean)
remains the default. CAPM and Hybrid Historical–CAPM are alternative inputs;
they do not change the covariance estimator, return panel, constraints, solver,
capital allocation or historical VaR/CVaR.

## Model

For an asset i and benchmark m, beta is the covariance of their excess returns divided by the variance of the benchmark excess returns.
The CAPM total expected return is rf + beta * ERP_m, where ERP is the
annual arithmetic expected excess return of the benchmark in the portfolio
currency. The same annual arithmetic risk-free rate already used by the
optimizer is used here. If the effective annual risk-free rate is 4.5%, its
arithmetic scale is 252*((1.045)^(1/252)-1), about 4.4021%. Historical rates are matched by the date the provider makes them available.

Hybrid = (1-alpha)*historical_mean + alpha*CAPM, with alpha between 0 and 1.
Example: rf=3%, ERP=6%, beta=1.2, historical mean=14%, alpha=0.5:
CAPM=10.2%, hybrid=12.1%. Alpha endpoints recover the corresponding estimates.

## Benchmarks and estimation

- Global (default): ACWI, iShares MSCI ACWI ETF (Nasdaq, USD, the index currency), an investable proxy, not the
  official MSCI index level. Shared default with Black-Litterman. The ETF can
  have fees, tracking error and trading-hours differences; it remains an ETF
  and is not automatically included in any user portfolio.
- Local, each on the home market of its index and in local currency: OEF (S&P 100, USD),
  EXS1.DE (DAX, EUR), MIBA.MI (FTSE MIB, EUR), CUKX.L (FTSE 100, GBp). A benchmark that
  closes with its stocks pairs synchronous daily returns. Saved settings with the
  defaults of earlier versions (IUSQ.DE, SXR8.DE, SXRW.DE) load with these.
  Editable per market group (settings key `mk_capm_local_<id>`, stable ids
  `sp100`, `dax40`, `ftsemib`, `ftse100`; the positional keys of earlier versions
  are migrated in saved portfolios, backups and the session). One resolver
  (`capm.resolve_benchmarks`) serves the tab and the engine, in this order:
  1. a manual override of the asset; 2. the asset is itself a configured
  benchmark (global, local, a custom group's or an override target) → itself,
  beta = 1; 3. its index groups (shipped and my own): one distinct benchmark →
  that one, different ones → an explicit choice among them, a group without a
  benchmark → a message; 4. otherwise the asset must be assigned a benchmark
  explicitly. The tab shows an Asset / Benchmark / Assignment table; overrides
  are optional. This is a multi-market heuristic,
  not a single-market CAPM equilibrium. The market-group labels are the catalog
  groups, not claims about the issuer's domicile.
- Beta window ends at the analysis end date, default five years. Daily,
  weekly (default) or monthly paired returns; match adjusted price endpoints first,
  after causal FX conversion to the analysis currency. Weekly/monthly use the
  last jointly available price in completed weeks or months and skip gaps in
  the period sequence. The week or month in progress is left out until its last
  day has a price or is over. Daily gaps can span multiple trading sessions.
  Effective sample dates and observation count are shown.
  Minimum matched observations: 60 daily, 26 weekly, 12 monthly. No future
  prices or filled-forward asset prices. Missing data, invalid prices and
  degenerate benchmark variance are errors, never silent zero betas.
- Market risk premium: Historical by default (new CAPM/Hybrid analyses);
  Manual stays selectable, with an editable 5% per benchmark (a modeling
  assumption, not a forecast). Historical ERP is one value per benchmark: 252 times the mean of its daily
  EXCESS returns R_m,t − r_f,t in the beta window, with r_f,t the rate of the
  chosen series known at the start of each day (annual arithmetic / 252) — the
  premium and the rate refer to the same dates. Subtracting today's rate from a
  historical mean would mix periods (with ten years of data it understated the
  premium by 1.1 pp with €STR, 1.75 pp with ^IRX, 1.9 pp with SONIA at the end
  of 2026). A custom rate is constant, so the two coincide. Betas are slopes of
  excess returns over the same per-period rates; returns before the rate
  history begins are not used (never filled backward). The CAPM line itself
  starts at today's r_f: μ = r_f + β·ERP. Historical ERP is
  not tied to each asset's shorter matched sample; beta frequency does not
  change this annualization. Negative premiums and negative betas are allowed.
- All prices and FX histories are cache-first. Fetch benchmark histories is
  explicit for custom symbols. All five default benchmark ETFs ship in seed/ and
  are updated by the existing workflow. Historical daily ERP requires an observed
  density within 85% to 110% of 252 returns per year.
- Changing estimator, benchmark, premium, frequency, window or weight
  invalidates the result. Benchmark/FX fingerprints invalidate stale results.
  Saved results store estimator settings, asset expected returns and CAPM
  diagnostics. Recalculation uses current data, not a point-in-time archive.

CAPM restricts the cross-sectional expected returns and may reduce estimation
noise; beta and the premium remain uncertain, and the model has empirical
limitations. A higher estimated frontier or Sharpe ratio is not evidence of
better out-of-sample performance. The optional comparison uses the same
covariance and constraints, and evaluates returns under each estimator.

References: Sharpe (1964), *Capital Asset Prices: A Theory of Market Equilibrium
under Conditions of Risk*, Journal of Finance 19(3), 425–442; Lintner (1965),
*The Valuation of Risk Assets and the Selection of Risky Investments in Stock
Portfolios and Capital Budgets*, Review of Economics and Statistics 47(1),
13–37. See also Benninga and Mofkadi, *Financial Modeling*, 5th ed., MIT Press,
2021, ch. 3 (CAPM), ch. 11 (efficient portfolios), ch. 13 (betas and SML).

FTSE catalog membership baseline (100 constituents after 1 October 2026):
https://en.wikipedia.org/wiki/FTSE_100_Index#Constituents ; official index:
https://www.londonstockexchange.com/en/indices/ftse-100/constituents .
The December review announced on 2 December 2026 becomes effective 21 December:
https://www.lseg.com/en/media-centre/press-releases/ftse-russell/2026/ftse-uk-index-series-quarterly-review-december-2026 .
Provider symbol mappings and descriptive metadata need live verification before release.
