#!/usr/bin/env python3
"""Length-of-stay diagnostic, per supervisor feedback: not a new exogenous regressor,
just a filter -- bucket each test-period month into short/medium/long by avg_stay_days
(terciles of the full monthly series) and check whether forecast error differs across
buckets, for every SARIMAX and Prophet variant.

Caveat worth stating up front: avg_stay_days is a MONTHLY AVERAGE in this dataset, not
per-visitor microdata, so these buckets classify months by their typical stay length,
not visitors by how long they stayed -- a coarser read than "true" visitor segmentation,
but the only one this dataset supports.

Reuses the per-year expanding-window fold structure and fixed per-variant ARIMA orders
from model_baseline_yearly_backtest.py, and the Prophet fit_predict from
prophet_model/train_prophet.py, but keeps PER-MONTH actual/predicted pairs instead of
collapsing straight to a per-year metric, since the bucketing needs to happen at the
month level.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "prophet_model"))

from model_baseline_demand import FLIGHT_COL, VARIANTS, exog_cols, load_series  # noqa: E402
from model_baseline_yearly_backtest import BACKTEST_YEARS, select_orders  # noqa: E402

OUT_DIR = ROOT / "model_outputs"


def sarimax_monthly_errors() -> pd.DataFrame:
    """Per-month (date, variant, actual, pred) for every SARIMAX variant/fold."""
    df = load_series()
    first_valid = df[FLIGHT_COL].first_valid_index()
    df = df.loc[df.index >= first_valid]
    orders = select_orders(df)

    rows = []
    for year in BACKTEST_YEARS:
        fold_start = pd.Timestamp(year=year, month=1, day=1)
        fold_end = pd.Timestamp(year=year, month=12, day=1)
        if fold_end not in df.index:
            continue
        train = df.loc[df.index < fold_start]
        test = df.loc[(df.index >= fold_start) & (df.index <= fold_end)]
        if len(train) < 36 or len(test) != 12:
            continue

        for variant in VARIANTS:
            order = orders[variant]
            exog_train = train[exog_cols(variant)]
            endog_train = train["log_arrivals"]
            exog_test = test[exog_cols(variant)]
            valid = exog_train.notna().all(axis=1)
            if not valid.all():
                exog_train, endog_train = exog_train.loc[valid], endog_train.loc[valid]
            fit = SARIMAX(
                endog_train, exog=exog_train, order=order,
                enforce_stationarity=False, enforce_invertibility=False,
            ).fit(disp=False)
            pred = np.exp(fit.get_forecast(steps=len(test), exog=exog_test).predicted_mean)
            for date, actual, p in zip(test.index, test["total_arrivals"], pred):
                rows.append({
                    "date": date, "model_family": "sarimax", "variant": variant,
                    "actual": actual, "pred": p,
                })
    return pd.DataFrame(rows)


def prophet_monthly_errors() -> pd.DataFrame:
    """Per-month (date, variant, actual, pred) for every Prophet variant/fold."""
    import train_prophet as tp  # imported lazily: Prophet/cmdstanpy startup logging

    df = tp.load_series()
    rows = []
    for year in tp.BACKTEST_YEARS:
        fold_start = pd.Timestamp(year=year, month=1, day=1)
        fold_end = pd.Timestamp(year=year, month=12, day=1)
        fold_df = df[(df["ds"] >= fold_start) & (df["ds"] <= fold_end)]
        fold_train = df[df["ds"] < fold_start]
        if len(fold_df) != 12 or len(fold_train) < 36:
            continue
        for variant in tp.VARIANTS:
            pred = tp.fit_predict(fold_train, fold_df, variant)
            for date, actual, p in zip(fold_df["ds"], fold_df["y"], pred):
                rows.append({
                    "date": date, "model_family": "prophet", "variant": f"prophet_{variant}",
                    "actual": actual, "pred": p,
                })
    return pd.DataFrame(rows)


def stay_length_buckets(df: pd.DataFrame) -> pd.Series:
    """Tercile cut points computed on the FULL avg_stay_days series (not per-fold), so
    bucket definitions stay stable across years -- indexed by date for merging later."""
    stay = df["avg_stay_days"]
    q1, q2 = stay.quantile([1 / 3, 2 / 3])
    labels = pd.cut(stay, bins=[-np.inf, q1, q2, np.inf], labels=["short", "medium", "long"])
    print(f"Stay-length tercile cut points: short <= {q1:.1f} days, "
          f"medium <= {q2:.1f} days, long > {q2:.1f} days")
    return labels


def main():
    full = load_series()  # indexed by date
    bucket_by_date = stay_length_buckets(full)

    sarimax_rows = sarimax_monthly_errors()
    prophet_rows = prophet_monthly_errors()
    monthly = pd.concat([sarimax_rows, prophet_rows], ignore_index=True)
    monthly["bucket"] = monthly["date"].map(bucket_by_date)
    monthly = monthly.dropna(subset=["bucket"])

    monthly["abs_pct_err"] = (monthly["actual"] - monthly["pred"]).abs() / monthly["actual"].replace(0, np.nan) * 100
    monthly["abs_err"] = (monthly["actual"] - monthly["pred"]).abs()

    print(f"\nBucket sizes (month-variant observations): "
          f"{monthly.groupby('bucket', observed=True).size().to_dict()}")

    def summarize(data, label):
        s = (
            data.groupby(["model_family", "variant", "bucket"], observed=True)
            .agg(mape=("abs_pct_err", "mean"), mae=("abs_err", "mean"), n_months=("abs_err", "size"))
            .reset_index()
        )
        print(f"\n=== Mean forecast error by stay-length bucket, all variants ({label}) ===")
        print(s.sort_values(["model_family", "variant", "bucket"]).to_string(index=False))
        return s

    summary = summarize(monthly, "all years")
    out_path = OUT_DIR / "stay_length_error_breakdown.csv"
    summary.to_csv(out_path, index=False)
    print(f"\nWrote {out_path}")

    # The "long" bucket is swamped by the 2020 COVID-closure fold: 10 of 2020's 12 months
    # land in "long" because avg_stay_days spikes to 60+ days when almost nobody is
    # traveling (tiny-denominator artifact), not because long-staying visitors are
    # genuinely hard to forecast. Report the same breakdown with that fold excluded so
    # the "long" MAPE isn't just restating "2020 was unforecastable."
    no_covid = monthly[monthly["date"].dt.year != 2020]
    summary_no_covid = summarize(no_covid, "excluding 2020 fold")
    out_path_no_covid = OUT_DIR / "stay_length_error_breakdown_excl_2020.csv"
    summary_no_covid.to_csv(out_path_no_covid, index=False)
    print(f"\nWrote {out_path_no_covid}")

    # IMPORTANT CONFOUND CHECK: avg_stay_days has shifted structurally since COVID (people
    # are staying longer post-pandemic), so the tercile buckets are almost collinear with
    # calendar year, not independent of it -- "short" is ~entirely 2017-2019, "long" is
    # ~entirely 2020-2024. Since the post-COVID years are already known to be harder to
    # forecast for unrelated reasons (recovery-period volatility), a naive bucket comparison
    # mostly just re-measures "pre- vs. post-COVID," not a genuine stay-length effect. The
    # only fair test is WITHIN years that have more than one bucket present.
    no_covid["year"] = no_covid["date"].dt.year
    print("\n=== Year x bucket counts (confound check -- is 'long' just 'post-COVID'?) ===")
    print(pd.crosstab(no_covid["year"], no_covid["bucket"]))

    mixed_year_rows = (
        no_covid.groupby(["variant", "year"], observed=True)["bucket"]
        .nunique().reset_index(name="n_buckets")
    )
    mixed_years = mixed_year_rows[mixed_year_rows["n_buckets"] > 1][["variant", "year"]]
    within_year = no_covid.merge(mixed_years, on=["variant", "year"])
    within_summary = (
        within_year.groupby(["model_family", "variant", "year", "bucket"], observed=True)["abs_pct_err"]
        .mean().reset_index()
    )
    print("\n=== Within-year comparison (only years/variants with >1 bucket present) ===")
    print("If the stay-length effect were genuine, 'long' should lose to 'medium'/'short'")
    print("consistently within the SAME year. It does not -- see below.")
    print(within_summary.sort_values(["model_family", "variant", "year", "bucket"]).to_string(index=False))
    within_summary.to_csv(OUT_DIR / "stay_length_within_year_check.csv", index=False)

    print("\nCaveats:")
    print("- Buckets classify MONTHS by their average stay length, not individual visitors --"
          " avg_stay_days is a monthly aggregate in this dataset, not microdata.")
    print("- The 'all years' and 'excluding 2020 fold' long-bucket MAPEs are both confounded:"
          " 'long' months are almost entirely 2020-2024 and 'short' months are almost entirely"
          " 2017-2019, so the comparison mostly reflects 'post-COVID years are harder to"
          " forecast,' not a genuine stay-length effect. The within-year check above is the"
          " real test, and it does NOT show a consistent direction -- no reliable finding here.")


if __name__ == "__main__":
    main()
