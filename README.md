# Retail Price Prediction & Customer Segmentation

Business-focused data science project analyzing a retail sales dataset to quantify the impact of customer segmentation on forecasted profit — the same line of work I later applied professionally during my supervised practicum at Auto Mercado (Costa Rica's largest supermarket chain).

**Course:** Data Mining, LEAD University — Team project (4 members)

## Business question

Retailers commonly forecast profit in aggregate, without accounting for differences in customer behavior. **Does segmenting customers before forecasting actually improve the accuracy of profit projections — and is it worth the added complexity?**

## Approach

1. **EDA & data preparation** — cleaning, feature engineering (weekday, weekend, holiday flags), correlation analysis on a retail sales dataset.
2. **Price modeling** — Random Forest regression to model unit price behavior from transaction-level features.
3. **RFM customer segmentation** — Recency, Frequency, Monetary value per customer, combined with dimensionality reduction (PCA, UMAP, t-SNE) and K-Means clustering to classify customers into Silver / Gold / Diamond tiers.
4. **New-customer classification** — a KNN model to assign a segment to customers not present in the original RFM analysis, so the pipeline generalizes beyond the historical dataset.
5. **Forecasting comparison** — Holt-Winters (Exponential Smoothing) profit forecasts for 2024, run two ways: aggregated (no segmentation) vs. segmented by tier, then compared against each other.

## Result

Across 8 forecast iterations, segmenting before forecasting **outperformed the aggregate forecast in every single run** (0.24% to 4.13% higher projected profit, ~2% on average). It never underperformed.

## Honest limitations

I'm including these because a portfolio project should show judgment, not just output:

- **This is a forecast-vs-forecast comparison**, not validated against actual 2024 sales. Unlike my later professional work (see [Auto Mercado practicum results](#)), there's no statistical significance test here — just consistency across 8 runs.
- **The project title says "pricing optimization,"** but what's actually implemented is price *prediction* (Random Forest), not optimization (which would require modeling price elasticity and solving for a profit-maximizing price). I want to be upfront about that gap rather than let the title overstate the work.
- The price regression's very high R² is likely influenced by lag-price features that are strongly correlated with the target — worth a critical eye rather than taking at face value.

## Stack

`Python` `Pandas` `Scikit-learn` `Statsmodels` `Matplotlib` / `Seaborn` `UMAP` `t-SNE`

## Repo contents

- `notebook/retail_price_prediction_segmentation.ipynb` — full analysis, code, and results (large output cells trimmed for repo size; re-run to regenerate plots)

---
*Team project — David Corrales, Sebastián Casanova, Alejandro Ocampo, Felipe León*
