This project prices rarely traded bonds and returns calibrated prediction intervals.
It generates reproducible synthetic data with temporal splits and a held-out market regime shift.
The spread model is selected between Ridge and histogram boosting using an internal validation fold.
Normalized Mondrian split conformal calibrates rating-by-liquidity intervals; online ACI adapts after observed outcomes.
The command-line quote and HTML report expose point prices, intervals, empirical coverage, and limitations.

## Architecture

```text
synthetic panel -> train-only features -> model + residual scale
       |                                      |
       +-> temporal calibration -> Mondrian conformal -> price intervals
       +-> shifted test outcomes -> online ACI -> metrics + report.html
```

## Run

```sh
make run
```

Windows (no make): `python -m venv .venv; .venv\Scripts\activate; pip install -r requirements.txt; python -m src.cli --full`.

This installs the pinned dependencies, evaluates 20 deterministic seeds of 5,000 bonds, and writes `outputs/metrics.json` and `outputs/report.html`.
Run the tested suite with `make test`. The Docker target is `make docker`.
Windows (no make): `python -m pytest -q`.

Dockerfile has not been built locally; Docker unavailable on the dev machine.

## Reading Outputs

`metrics.json` contains per-seed results, mean and standard deviation of coverage, price/spread error, interval width, per-group coverage, and baseline comparisons. The self-contained HTML report embeds all plots and can be opened locally. Post-shift coverage is reported separately because exchangeability is broken by design.

The quote interface is:

```sh
python -m src.cli --rating BBB --sector NBFC --tenor 3.5 --coupon 9.5 --issue-size 200 --days-since-trade 120
```

## Interview Cheat-Sheet

**30-second pitch:** A transparent tabular model predicts spread and a separate model estimates local residual scale. A held-out calibration set turns normalized errors into finite-sample prediction intervals, grouped by rating and liquidity. Prices follow by monotone yield-to-price conversion; a sequential online update responds when observed residuals reveal a regime shift.

**Why conformal over Bayesian:** It calibrates empirical coverage from held-out residuals without requiring a posterior model or prior choices. It is an interval wrapper around simple predictors.

**Why normalized and Mondrian:** Normalization adjusts interval size for predictable heteroskedasticity; rating/liquidity grouping avoids assuming identical residual distributions across those important cohorts. Sparse cells use pooled scores.

**Limitations:** Split conformal's finite-sample marginal guarantee relies on calibration/test exchangeability. A regime shift violates that assumption; ACI can adapt only after outcomes arrive and cannot foresee a change. Synthetic data is not market validation, the small model omits many contractual and macroeconomic details, and online updates assume outcomes become observable.