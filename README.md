# Retail Price Prediction & Customer Segmentation

Business-focused data science project analyzing a retail sales dataset to quantify the impact of customer segmentation on forecasted profit.

**Course:** Data Mining, LEAD University — Team project (4 members). Research supported by LEAD University (No. 2024-II BCD7213).

## Business question

Retailers commonly forecast profit in aggregate, without accounting for differences in customer behavior. **Does segmenting customers before forecasting actually improve the accuracy of profit projections — and is it statistically significant, or just noise?**

## Approach

1. **EDA & data preparation** — cleaning, feature engineering (weekday, weekend, holiday flags), correlation analysis on a retail sales dataset (no significant outliers; variables approximately normally distributed).
2. **Price modeling** — Random Forest regression to model unit price behavior from transaction-level features (MAE 0.36, R² 1.00 — see honest caveat below).
3. **RFM customer segmentation** — Recency, Frequency, Monetary value per customer, combined with dimensionality reduction (PCA, UMAP, t-SNE) and K-Means clustering to classify customers into Silver (1,211) / Gold (1,807) / Diamond (982) tiers.
4. **New-customer classification** — a KNN model to assign a segment to customers not present in the original RFM analysis, so the pipeline generalizes beyond the historical dataset. **96% overall accuracy** (precision 0.95–0.98, recall 0.96–0.97 across all three segments).
5. **Forecasting comparison** — Holt-Winters (Exponential Smoothing) profit forecasts for 2024, run two ways: aggregated (no segmentation) vs. segmented by tier, across 8 iterations each, then benchmarked against each other **and against actual 2023 profit**.

## Results

- **Actual 2023 profit:** $664,647,033.12
- Segmented forecasts for 2024 averaged **$680.78M** (+$16.13M vs. 2023 actual), with the best iteration projecting **$694.61M** (+$29.97M vs. 2023 actual).
- Segmenting before forecasting **outperformed the aggregate (unsegmented) forecast in all 8 of 8 iterations** — average uplift of **$13.3M (~2%)**, ranging from 0.24% to 4.13%, never negative.
- **Statistical validation:** a Wilcoxon signed-rank test on the 8 paired iterations returned **p = 0.0078**, rejecting the null hypothesis that segmented and unsegmented forecasts come from the same distribution. I independently re-ran this test against the raw data to confirm the result before including it here.

## Limitations

- **The project title says "pricing optimization,"** and the paper's methodology section frames the regression step the same way. What's actually implemented is price *prediction* (Random Forest), not optimization in the strict sense (which would require modeling price elasticity and solving for a profit-maximizing price).
- The price regression's very high R² is likely influenced by lag-price features that are strongly correlated with the target — worth a critical eye rather than taking at face value.
- The 2024 "profit" figures are forecasts, not observed outcomes — the statistical test validates that segmentation *changes the forecast in a consistent, non-random direction*, not that the forecast itself will prove accurate once 2024 real data is observed.

## Stack

`Python` `Pandas` `Scikit-learn` `SciPy` `Statsmodels` `Matplotlib` / `Seaborn` `UMAP` `t-SNE`

## Repo contents

- `paper/retail_pricing_segmentation_paper.pdf` — the full academic paper (IEEE format), including literature review, related work, and complete methodology
- `notebook/retail_price_prediction_segmentation.ipynb` — full analysis, code, and results

---
*Team project — David Corrales, Sebastián Casanova, Alejandro Ocampo, Felipe León*
