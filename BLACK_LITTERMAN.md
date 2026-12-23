# Black–Litterman optimization

## Workflow

1. Select the assets, date range, analysis currency and risk-free rate.
2. Review market capitalizations and enter market risk aversion δ. The default is 2.5. The market portfolio weights are each asset's capitalization in the analysis currency divided by the total for the selected universe.
3. Calculate market-implied returns. Enter optional absolute or relative views and prior uncertainty τ. A view is used once all its cells are filled; the result tells how many were used. The default is 0.05. Each view has a standard error in percentage points.
4. Calculate the posterior and select an optimization objective. The results show the change in expected returns and weights from the market portfolio.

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
