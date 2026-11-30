#!/usr/bin/env python3
"""Walk-forward, RMSE-scored SARIMA order search (Brownlee, Deep Learning for Time
Series Forecasting, ch. 13 -- "How to Develop SARIMA Models for Univariate
Forecasting"), adapted for exogenous regressors and applied to all 4 of this
project's variants, as an alternative to the BIC-based order selection in
model_baseline_demand.py / model_baseline_yearly_backtest.py.

The book's own grid also searches seasonal_order (P,D,Q,m), but every one of its
case studies is purely univariate -- it has no other way to capture seasonality.
This project already encodes seasonality as exogenous regressors (month dummies /
high_season dummy), so seasonal_order is deliberately NOT searched here: stacking
SARIMA's own seasonal term on top of those dummies would double-count seasonality
two different ways. Only (p, d, q) and trend are searched; d is fixed by the same
ADF-based choice model_baseline_demand.py already makes, shared across variants.

To avoid leakage, each candidate config is scored by walk-forward validation using
ONLY the last 12 months of the *training* set as a validation ladder (expanding
window, one-step-ahead, refit at each step with the real value added back in). The
actual held-out 12-month test period and every yearly-backtest fold are never seen
during hyperparameter selection.

Purely additive: does not modify model_baseline_demand.py, model_baseline_yearly_backtest.py,
or the dataset. Writes its own output files for a direct side-by-side comparison against
the existing BIC-selected results.
"""
import warnings
from multiprocessing import cpu_count

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.statespace.sarimax import SARIMAX

from model_baseline_demand import (
    FLIGHT_COL, OUT_DIR, VARIANTS, exog_cols, load_series, score,
)

warnings.filterwarnings("ignore", category=ConvergenceWarning)

TEST_MONTHS = 12
VAL_MONTHS = 12  # walk-forward validation ladder, carved out of the training set only
P_RANGE = range(0, 4)
Q_RANGE = range(0, 4)
TREND_OPTIONS = ["n", "c", "t", "ct"]
BACKTEST_YEARS = range(2017, 2026)  # same as model_baseline_yearly_backtest.py


def sarima_configs(d):
    configs = []
    for p in P_RANGE:
        for q in Q_RANGE:
            if p == 0 and q == 0:
                continue
            for trend in TREND_OPTIONS:
                configs.append((p, d, q, trend))
    return configs


def one_step_forecast(history_endog, history_exog, order, trend, next_exog_row):
    model = SARIMAX(
        history_endog, exog=history_exog, order=order, trend=trend,
        enforce_stationarity=False, enforce_invertibility=False,
    )
    fit = model.fit(disp=False)
    pred = fit.get_forecast(steps=1, exog=next_exog_row.to_frame().T).predicted_mean.iloc[0]
    return pred


def walk_forward_validate(endog_train, exog_train, order, trend, n_val):
    """Expanding-window, one-step-ahead validation over the LAST n_val months of
    endog_train/exog_train -- these months are still part of the training set, kept
    separate from the real 12-month holdout and yearly-backtest folds."""
    split = len(endog_train) - n_val
    seed_endog = list(endog_train.iloc[:split])
    seed_exog = exog_train.iloc[:split]
    val_endog = endog_train.iloc[split:]
    val_exog = exog_train.iloc[split:]

    preds, actuals = [], []
    history_endog = pd.Series(seed_endog, index=exog_train.index[:split])
    history_exog = seed_exog.copy()
    for i in range(n_val):
        next_exog_row = val_exog.iloc[i]
        try:
            pred_log = one_step_forecast(history_endog, history_exog, order, trend, next_exog_row)
        except Exception:
            return None
        preds.append(np.exp(pred_log))
        actuals.append(np.exp(val_endog.iloc[i]))
        history_endog = pd.concat([history_endog, val_endog.iloc[[i]]])
        history_exog = pd.concat([history_exog, val_exog.iloc[[i]]])

    actuals = pd.Series(actuals)
    preds = pd.Series(preds)
    rmse = float(np.sqrt(((actuals - preds) ** 2).mean()))
    return rmse


def score_config(cfg, endog_train, exog_train, n_val):
    p, d, q, trend = cfg
    rmse = walk_forward_validate(endog_train, exog_train, (p, d, q), trend, n_val)
    return (cfg, rmse)


def grid_search_walkforward(endog_train, exog_train, d, n_val=VAL_MONTHS):
    configs = sarima_configs(d)
    results = Parallel(n_jobs=cpu_count())(
        delayed(score_config)(cfg, endog_train, exog_train, n_val) for cfg in configs
    )
    table = pd.DataFrame(
        [(p, d_, q, t, rmse) for (p, d_, q, t), rmse in results],
        columns=["p", "d", "q", "trend", "val_rmse"],
    )
    table = table.dropna(subset=["val_rmse"]).sort_values("val_rmse")
    return table


def run_adf_pick_d(train_log_arrivals):
    stat, pval, *_ = adfuller(train_log_arrivals.dropna(), autolag="AIC", result_object=False)
    if pval < 0.05:
        return 0
    stat2, pval2, *_ = adfuller(train_log_arrivals.diff().dropna(), autolag="AIC", result_object=False)
    return 1 if pval2 < 0.05 else 2


def fit_full_and_forecast(endog_train, exog_train, order, trend, exog_test, n_test):
    valid = exog_train.notna().all(axis=1)
    if not valid.all():
        exog_train = exog_train.loc[valid]
        endog_train = endog_train.loc[valid]
    fit = SARIMAX(
        endog_train, exog=exog_train, order=order, trend=trend,
        enforce_stationarity=False, enforce_invertibility=False,
    ).fit(disp=False)
    pred = np.exp(fit.get_forecast(steps=n_test, exog=exog_test).predicted_mean)
    return fit, pred


def main():
    df = load_series()
    first_valid = df[FLIGHT_COL].first_valid_index()
    df = df.loc[df.index >= first_valid]

    train_full = df.iloc[:-TEST_MONTHS]
    test_full = df.iloc[-TEST_MONTHS:]
    d = run_adf_pick_d(train_full["log_arrivals"])
    print(f"Using d={d} (ADF-based, shared across variants, same logic as model_baseline_demand.py)")

    best_configs = {}
    holdout_rows = []
    for variant in VARIANTS:
        print(f"\n=== Walk-forward grid search: variant={variant!r} ===")
        exog_train_full = train_full[exog_cols(variant)]
        endog_train_full = train_full["log_arrivals"]
        valid = exog_train_full.notna().all(axis=1)
        if not valid.all():
            exog_train_full = exog_train_full.loc[valid]
            endog_train_full = endog_train_full.loc[valid]

        table = grid_search_walkforward(endog_train_full, exog_train_full, d)
        print(table.head(5).to_string(index=False))
        best = table.iloc[0]
        order = (int(best["p"]), int(best["d"]), int(best["q"]))
        trend = best["trend"]
        best_configs[variant] = (order, trend)
        print(f"-> selected order={order}, trend={trend!r} (walk-forward val RMSE={best['val_rmse']:.1f})")

        exog_test = test_full[exog_cols(variant)]
        fit, pred = fit_full_and_forecast(endog_train_full, exog_train_full, order, trend, exog_test, TEST_MONTHS)
        mape, mae, rmse = score(test_full["total_arrivals"], pred, f"WalkForward[{variant}]")
        holdout_rows.append({"model": variant, "order": str(order), "trend": trend,
                              "mape": mape, "mae": mae, "rmse": rmse})

    pd.DataFrame(holdout_rows).to_csv(OUT_DIR / "walkforward_eval_metrics.csv", index=False)
    print(f"\nWrote {OUT_DIR / 'walkforward_eval_metrics.csv'}")

    print("\n=== Yearly expanding-window backtest using walk-forward-selected configs ===")
    yearly_rows = []
    for year in BACKTEST_YEARS:
        fold_start = pd.Timestamp(year=year, month=1, day=1)
        fold_end = pd.Timestamp(year=year, month=12, day=1)
        if fold_end not in df.index:
            continue
        train = df.loc[df.index < fold_start]
        test = df.loc[(df.index >= fold_start) & (df.index <= fold_end)]
        if len(train) < 36 or len(test) != 12:
            continue
        actual = test["total_arrivals"]
        for variant in VARIANTS:
            order, trend = best_configs[variant]
            exog_train = train[exog_cols(variant)]
            endog_train = train["log_arrivals"]
            exog_test = test[exog_cols(variant)]
            valid = exog_train.notna().all(axis=1)
            if not valid.all():
                exog_train, endog_train = exog_train.loc[valid], endog_train.loc[valid]
            fit = SARIMAX(
                endog_train, exog=exog_train, order=order, trend=trend,
                enforce_stationarity=False, enforce_invertibility=False,
            ).fit(disp=False)
            pred = np.exp(fit.get_forecast(steps=len(test), exog=exog_test).predicted_mean)
            mape, mae, rmse = score(actual, pred, f"{year} [{variant}]")
            yearly_rows.append({"year": year, "model": variant, "mape": mape, "mae": mae, "rmse": rmse})

    pd.DataFrame(yearly_rows).to_csv(OUT_DIR / "walkforward_yearly_backtest.csv", index=False)
    print(f"Wrote {OUT_DIR / 'walkforward_yearly_backtest.csv'}")

    print("\n=== BIC-selected vs. walk-forward-selected: holdout comparison ===")
    bic_metrics = pd.read_csv(OUT_DIR / "baseline_eval_metrics.csv")
    wf_metrics = pd.DataFrame(holdout_rows)
    comparison = bic_metrics.merge(wf_metrics, on="model", suffixes=("_bic", "_walkforward"), how="inner")
    print(comparison[["model", "mape_bic", "mape_walkforward", "mae_bic", "mae_walkforward",
                       "rmse_bic", "rmse_walkforward"]].to_string(index=False))


if __name__ == "__main__":
    main()
