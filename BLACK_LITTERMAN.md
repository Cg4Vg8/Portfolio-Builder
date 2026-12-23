# Black–Litterman optimization

The model starts from the returns that would make today's market the best portfolio, then moves them towards your opinions, each as much as you trust it. With no opinion the result is the market itself.

## Workflow

1. **Investment universe.** Choose the assets, the dates, the analysis currency and the risk-free rate. As in Markowitz, the period starts from the last 5 years and the table shows the assets with at least 5 years of history (*Coverage*).
2. **Market equilibrium.** Check the market capitalizations and press *Calculate market-implied returns*. *Model settings* (closed) holds the market risk aversion δ (2.5), the prior uncertainty τ (0.05) and the covariance: the defaults suit most cases.
3. **Investor views.** Write only what you disagree with. An *absolute* view is the expected annual return of one asset, a *relative* view the difference between two. A row is used once all its cells are filled.
4. **Portfolio optimization.** The portfolio follows the views as you type: there is no second button. Choose the objective and, if needed, the limits. The table and the chart start from the largest changes against the market.

## How much a view counts

*Uncertainty* is one standard error in percentage points: 8% with an uncertainty of 3 means "probably between 5% and 11%". *Strength*, in the table **What your views change**, translates it: how far the view alone moves the return from the market-implied one (0%) to yours (100%).

strength = pCpᵀ / (pCpᵀ + s²), with C = τΣ, p the row of the view and s its uncertainty.

Example: the market implies 5.90% for a stock with a volatility of 19.07%, you expect 8.75% with an uncertainty of 3 points. Then pCpᵀ = 0.05 × 0.1907² = 0.00182, s² = 0.0009, the strength is 66.9% and the return used is 5.90% + 66.9% × 2.85% = 7.81%. With an uncertainty of 1 point the strength is 94.8%.

A view also moves the assets related to its own, in proportion to their covariance. The *Global Minimum Variance* weights do not use expected returns, so no view changes them.

## Market capitalization

Stocks use the latest eligible shares outstanding multiplied by a cached Close near the analysis date. ETFs and funds use fund size as their reference amount. The app converts currencies and shows the source of each value. The market portfolio represents the selected universe.

**Fetch missing market capitalizations** refreshes dated share records or fund sizes where applicable. When dated share counts cannot support today's result, the app can use Yahoo's current equity market cap. A quote in pence is checked against the order of magnitude of the capitalization implied by the price and reported share count before using pounds. Today's values are usable for today's analysis. Historical analyses require a value available at the requested date. Supply a dated manual value for any asset the cache and provider cannot cover.

The calculation requires one positive amount per asset and exchange rates for foreign amounts. The capitalization table reports missing inputs. For an issuer with more than one selected listing, the calculation uses the listing with the largest usable capitalization in the analysis currency. Ties are resolved by ticker. The app shows the representative for each skipped listing, and the original selection stays visible in Investment universe.

## Model

The Black–Litterman tab opens with Ledoit–Wolf selected for annualized covariance Σ in the analysis currency. It shrinks the sample covariance toward a scaled identity matrix. Historical sample is the initial selection in the Markowitz tab. Both tabs also offer a global index model (one benchmark for all assets) and a local index model (each asset uses its market benchmark). See [Covariance estimation](COVARIANCE.md). The default frequency is selected automatically from the markets and the available sample. Weekly estimates use completed weeks. Results show the number of observations and, for Ledoit–Wolf, the shrinkage intensity. The equilibrium excess return vector is π = δΣw, with total returns μ₀ = r_f 1 + π.

An absolute view puts +1 on one asset and specifies its annual total return. The model subtracts the risk-free rate to express the target in excess-return units. A relative view puts +1 on the first asset and −1 on the second and specifies the difference in annual returns.

Prior uncertainty is C = τΣ. Independent view errors give a diagonal Ω containing the squared standard errors. For example, an 8% absolute view with a 3-point standard error enters as a total return of 0.08 and a view variance of 0.03². Keeping Ω fixed as τ increases gives views more influence. The Bayesian posterior total returns are

μ = μ₀ + CPᵀ(PCPᵀ + Ω)⁻¹(Q − Pπ),

where Q is expressed in excess-return units. With zero views, μ equals μ₀. The optimizer uses Σ for portfolio risk and applies the selected constraints and objective. VaR and CVaR use the historical return panel.

## Saved analyses

Saved portfolios record the price field used for every asset, the covariance estimator and its sample size. Opening a portfolio for recalculation uses the current market-cap workflow. The app flags older settings and views that need review.

Reference: Fischer Black and Robert Litterman, [Global Portfolio Optimization](https://oldmoodle.novasbe.pt/pluginfile.php/664905/mod_folder/content/0/Articles/Black_Litterman_1992.pdf), Financial Analysts Journal, 1992.
