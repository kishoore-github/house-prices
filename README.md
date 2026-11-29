# House Prices EDA
Cleaning and exploring Kaggle's House Prices data (Ames, Iowa: 1460 houses, 81 columns).

## Data
Download `train.csv` and `data_description.txt` from the Kaggle competition page into `data/`.

## Findings
- Many "missing" values meant "feature absent" (no pool, no garage), not unknown. Filled with "None"; real unknowns filled by neighborhood median / mode.
- SalePrice is right-skewed (skew 1.8); log1p brings it to 0.12.
- Removed 2 unfinished-at-sale houses (GrLivArea > 4000, price < 300k) that broke the price-vs-size trend.
- OverallQual (r = 0.80) and GrLivArea (0.74) correlate most with price; neighborhood also matters a lot.
- GrLivArea is an exact sum of three floor-area columns. A PCA of the top 8 features puts 55% of the variation in one "big, well-built house" direction.

## Run
`uv sync` then `uv run python src/house_prices_eda/__init__.py`

| Model | MAE | RMSE | R² |
| Baseline (median) | $54,472 | $72,423 | ~0 |
| Linear regression (36 numeric features) | $20,526 | $27,466 | 0.851 |

only numeric columns are used, fill values are computed on all rows, and Ridge, categorical encoding, and cross-validation are planned.