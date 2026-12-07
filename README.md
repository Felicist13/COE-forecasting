# Can I Buy a Car in 10 Years if I get a job?

Forecasting Singapore's resident population and the Category A COE premium.

A self-directed time series project, built with *Forecasting:
Principles and Practice* by Hyndman and Athanasopoulos as the reference. The full write-up 
is in `Project2026_COE Forecasting.pdf`.

## What is here

1. `01. Population Modelling and Forecasting.ipynb` builds a univariate model of
   the resident population, 1980 to 2025, and forecasts ten years ahead. ARIMA and
   ETS candidates are raced on AICc, the Ljung-Box residual screen, and holdout MASE.

2. `02. COE Forecasting.ipynb` tests whether that population forecast and the
   government's published quota improve a forecast of the Category A COE premium,
   using dynamic regression, meaning a regression with ARIMA errors.

## Result

The population model works and its 2025 backtest holds. The dynamic regression does
not. This is due to complications such as incompatible time intervals between biweekly coe and 
annual population and difficulty in obtaining multiple step ahead quota. 
Quota has a real and statistically significant relationship with the premium, and still makes 
the forecast worse, even when the model is handed the true published future quota. 
The best forecast of the premium stays univariate, with wide intervals.

## Limitations and what I would do differently

I built this project in the summer after Year 1, before I had studied regression or the theory
behind time series models. I could fit ETS, ARIMA and ARIMAX models, but I did not always 
understand the underlying intuition behind the numbers it churned out. 
I relied on rereading the material, and on LLMs to make sense of topics I was unsure of 
and to help draft parts of the report.

The clearest example is the attempt to forecast over a long horizon using ARIMA models. 
As the forecast horizon grows, the AR and MA terms in an ARIMA model fade out. 
The forecast is then set by the constant and the order of differencing. 
I did not catch this when I wrote the report.

These points are noted in the report where they apply. I have kept the project up because the data pipeline, 
the out of sample model comparison and the population results still stand.

## Running it

Python 3.13 with pandas, numpy, matplotlib and statsmodels 0.14. Run the notebooks
from the repository root, since they read from `data/` and import from `src/`.
