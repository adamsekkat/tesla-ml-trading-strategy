# Tesla — Long-Only Trading Signals with Machine Learning

Academic group project, IMAFA (Introduction to Machine Learning in Finance), 2025–2026.

**Authors:** Adel Kechid, Adam Sekkat, Adrien Parsekian.

## Objective

Investigate whether a classifier can generate daily long/flat decisions for Tesla using historical closing prices. No shorts or leverage are assumed. The target is the sign of the forward 10-day price return.

## Methodology

- 3,152 daily observations from June 2010 to January 2023.
- 23 technical features representing trend, momentum, volatility and technical indicators.
- Chronological 60/20/20 train/validation/test split; training-only standardization.
- Logistic regression baseline; comparison with random forest, gradient boosting and K-nearest neighbors.
- TimeSeriesSplit cross-validation, Optuna ROC AUC optimization, SHAP and feature selection.
- Validation-set Youden threshold; one-day delayed position signals and out-of-sample comparison with buy-and-hold.

## Reproduction

Use Python 3 and install the requirements:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tesla_trading_ml.py
```

The script expects `TESLA.csv` alongside it, with `Date` and `Close` columns. The companion notebook `tesla_trading_ml.ipynb` presents the methodology interactively (Jupyter required separately). Optimization may take time and results may vary with library versions. The original academic report and generated figures are included for reference.

## Findings and limitations

The original report found test ROC AUC around 0.55, materially lower than training AUC, indicating overfitting. Both the long/flat strategy and buy-and-hold lost money on the supplied test sample. The long/flat strategy had lower measured volatility and drawdown in that sample. These are academic backtest observations, not evidence of prospective profitability.

The supplied data's provenance and corporate-action adjustments (including stock splits) have not been independently verified. Large apparent price changes may be mechanical corporate actions; the original reported performance is therefore not an independently validated live-trading result. The reported backtest should be revisited with verified split-adjusted prices, purged cross-validation with an embargo for the overlapping forward labels, preprocessing inside each fold, and explicit transaction costs and slippage. The original code and report are retained, without retroactively changing results.

This repository is public for academic portfolio review. Adam Sekkat has confirmed permission from the group contributors for public release and permission to redistribute the supplied CSV; these permissions have not been independently verified. No open-source license has been applied.
