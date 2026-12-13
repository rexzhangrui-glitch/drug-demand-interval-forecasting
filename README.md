# Drug Demand Interval Forecasting

LSTM and MC Dropout for pharmacy drug-demand point and interval forecasting.

This repository documents the implementation of **LIFT** (*LSTM Interval Forecasting with Temporal-fusion*), a study on daily demand forecasting for community pharmacies. The model combines historical sales with year, month, and weekday features, then uses Monte Carlo Dropout to estimate a 95% prediction interval.

## Method

- Input: a sliding window of daily sales plus calendar features (`Year`, `Month`, `Weekday`).
- Network: two LSTM layers (64 and 32 units), dropout, a 16-unit dense layer, and a scalar output.
- Uncertainty: repeated stochastic forward passes with dropout active; the 2.5th and 97.5th percentiles form a 95% interval.
- Evaluation: MAE, RMSE, relative MAE, and empirical interval coverage.

The three evaluated ATC groups use drug-specific settings:

| Drug | Time window | Dropout | MC samples |
| --- | ---: | ---: | ---: |
| N02BE | 30 days | 0.30 | 150 |
| N02BA | 21 days | 0.35 | 250 |
| N05B | 21 days | 0.30 | 300 |

## Reported results

Data from 2014-2019 are split chronologically: 2014-2018 for training and 2019 for testing.

| Drug | MAE | Relative MAE | 95% interval coverage |
| --- | ---: | ---: | ---: |
| N02BE | 8.78 | 29.12% | 76.5% |
| N02BA | 1.68 | 41.95% | 70.4% |
| N05B | 3.27 | 36.76% | 51.9% |

The source sales workbook is not redistributed here. The paper identifies the underlying 2014-2019 Wellness Pharmacy daily-sales record as a public dataset originally shared on Kaggle. Users should obtain the data from its original source and pass it to the script below.

## Run

```bash
python -m pip install -r requirements.txt
python src/train_forecast.py --data /path/to/sales_daily.csv --drug N02BE
```

The expected CSV columns are `datum`, `Year`, `Month`, `Weekday Name`, and the selected ATC drug column. Predictions and evaluation metrics are written to `outputs/N02BE/`.

## Scope

This is a research and inventory-planning prototype, not a clinical decision system. Performance varies substantially by demand regime: the interval is most informative for continuous, high-volume demand and is less reliable for intermittent prescription-driven demand.

## Authors

Rui Zhang, Qiaoshi Xie, and Xuanhui Zhang.
