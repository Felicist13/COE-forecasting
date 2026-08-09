# Can I Buy a Car in 10 Years if I get a job?

Forecasting Singapore's resident population and the Category A COE premium.

A self-directed time series project, built while working through *Forecasting:
Principles and Practice* by Hyndman and Athanasopoulos. The full write up,
including the parts that failed, is in `Project2026_COE Forecasting.pdf`.

## What is here

1. `01. Population Modelling and Forecasting.ipynb` builds a univariate model of
   the resident population, 1980 to 2025, and forecasts ten years ahead. ARIMA and
   ETS candidates are raced on AICc, the Ljung-Box residual screen, and holdout MASE.

2. `02. COE Forecasting.ipynb` tests whether that population forecast and the
   government's published quota improve a forecast of the Category A COE premium,
   using dynamic regression, meaning a regression with ARIMA errors.

## Result

The population model works and its 2025 backtest holds. The dynamic regression does
not. Population turns out to be a spurious level correlation that disappears once
both series are differenced. Quota has a real and statistically significant
relationship with the premium, and still makes the forecast worse, even when the
model is handed the true published future quota. The best forecast of the premium
stays univariate, with wide intervals.

## Running it

Python 3.13 with pandas, numpy, matplotlib and statsmodels 0.14. Run the notebooks
from the repository root, since they read from `data/` and import from `src/`.

The scripts in `checks/` verify specific claims made in the paper. Run them from the
root as well, for example `python checks/checks_mase_horizon.py`.
