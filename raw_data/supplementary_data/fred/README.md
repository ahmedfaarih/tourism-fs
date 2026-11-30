# FRED supplementary data

`usd_rub_monthly.csv` — monthly average of daily RUB-per-USD rates, FRED series
`CCUSMA02RUM618N` ("Currency Conversions: US Dollar Exchange Rate: Average of Daily Rates:
National Currency: USD for Russia", OECD-sourced), pulled 2026-11-30 from
`https://fred.stlouisfed.org/graph/fredgraph.csv?id=CCUSMA02RUM618N`.

Added because MMA's `exchange_rates.json` (the project's usual FX source) tracks 21 currencies
but not the Russian ruble, and the supervisor asked to check whether the currencies of the
countries that actually send the most tourists (China, Russia, EU) matter more as regressors
than the pegged MVR/USD rate. `code/clean_tourism_dataset.py` converts this RUB-per-USD series
into "Russian ruble" (MVR per RUB) using the already-merged MVR/USD rate, matching the unit
convention of the "Chinese yuan" / "Euro" columns.

Covers 1992-06 through 2026-10, so it fully spans the tourism dataset's 2009-01–2026-07 range.
