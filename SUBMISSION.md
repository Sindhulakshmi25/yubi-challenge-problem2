# Problem 2 - Illiquid Asset Valuation & Uncertainty Calibration

**Candidate Name:** Sindulakshmi
**College | Roll Number:** College of engineering, Anna university, Guindy,| 2023103587
**GitHub Link:** (https://github.com/Sindhulakshmi25/yubi-challenge-problem2.git)
**Commit Hash:** [see submission message]

## 1 Problem Definition

Estimate a rarely traded bond's clean price and an empirically assessed interval from sparse bond and market data. A deliberate test-period spread shift separates exchangeable calibration from shifted performance.

## 2 Solution Approach

Users enter bond terms; the model predicts spread/scale, calibrates rating/liquidity intervals, converts them to prices, and flags stale/OOD quotes. Histogram boosting won validation across 20 seeds; Ridge is the baseline. Train-only comparables and pooled fallback address sparse cohorts. Transparent, but adapts only after outcomes.

## 3 User Interface

The CLI prints point price, lower/upper price, confidence, spread-width proxy, and `LOW_CONFIDENCE`. `outputs/report.html` is self-contained and includes calibration, group, temporal recovery, and prediction plots; `outputs/metrics.json` contains machine-readable per-seed results and baselines.

## 4 System Architecture & Technical Approach

A seeded generator creates 5,000 bonds in 60/20/20 temporal splits with a +125 bps 2023 test shift. Features cover rating, sector, terms, staleness, market factor, and liquid-train comparables. Validation selects Ridge or histogram boosting; a second Ridge estimates log absolute residual scale. Score: `abs(y - prediction) / sigma`.

Mondrian split conformal uses rating x (0-3 trades versus liquid) cells; cells under 40 observations fall back to pooled calibration scores. For `n` scores, its finite-sample rank is `ceil((n+1)(1-alpha))`; if a rank is unsupported, the group falls back to pooled scores. ACI updates `alpha[t+1] = clip(alpha[t] + gamma * (target_alpha - miss[t]))`, with `gamma=0.02`. Its next quantile also includes only previously observed online residual scores, appended after each prediction; no current or future label enters the interval. Spread endpoints convert monotonically to price and are clipped to [1, 200].

## 5 Invariants, Concurrency & Edge Conditions

Pricing round-trips to 1e-9; bounds are ordered and positive. Seeds are fixed, splits disjoint, and comparables train-only. Invalid inputs fail clearly; empty batches and missing quotes are supported. Parallel runs need separate output directories.

## 6 Empirical Benchmarks

Actual run: Python 3.13.7, numpy 2.3.3, pandas 2.3.3, scikit-learn 1.7.2, scipy 1.16.2, matplotlib 3.10.6; 20 seeds x 5,000 synthetic bonds, 60/20/20 temporal split, heteroskedastic Student-t(5) noise, +125 bps test shift. Runtime varied 42.04-44.22 s end-to-end; final metrics.json internal runtime: 40.45 s.

| Metric | Mean +/- std across 20 seeds |
|---|---:|
| Static coverage, nominal 80% (shifted test) | 1.4% +/- 0.4% |
| Static coverage, nominal 90% (shifted test) | 2.8% +/- 0.9% |
| Static coverage, nominal 95% (shifted test) | 5.5% +/- 2.0% |
| ACI coverage, nominal 90% (shifted test) | 87.9% +/- 0.5% |
| Mean width / pinball / Winkler, 90% spread interval | 62.2 +/- 4.2 bps / 95.2 +/- 1.8 / 1,904.0 +/- 35.1 |
| MAE / RMSE, clean price points | 6.56 / 7.44 +/- 0.10 / 0.11 price points |
| MAE / RMSE, spread points | 122.2 / 124.7 +/- 0.9 / 0.9 bps |

A separate unseen seed (817), with shift disabled, achieved 89.3% static 90% coverage. Synthetic evidence is not market validation. The shift breaks exchangeability; ACI improves coverage but misses nominal 90% on average. Seed-0 baseline 90% coverage / price MAE: model Gaussian 1.1% / 6.65; comparable Gaussian 11.7% / 5.26; last trade 1.7% / 6.28; unnormalized conformal 0.7% / 6.65. Group and shift results are in the report/JSON.

## 7 Trade-offs & Scalability

At 10x (50,000 bonds per seed), bottlenecks are repeated histogram-boosting fits, per-bond Python cash-flow pricing, and nearest-distance calculations. Keep the 500-row reference, vectorize pricing, cache features, and parallelize seeds into separate output directories. Larger calibration samples improve tail resolution but use more memory; sparse groups still need pooling.
Across 20 seeds, 3.38% of test market-factor values (max 8.25%) fall outside each seed's train min-max, so 96.6% are in-range; the +125 bps change is a hidden target shift, not a broad factor-range excursion. The effective shift averages 124.3 bps versus 40.2 bps test-noise SD (3.1x); seed 0's 122.2 bps residual bias dwarfs the 22.3 bps mean 80% interval half-width, so exchangeability failure dominates.

## 8 AI Assistance Audit Log

Tools: Google Antigravity (Gemini; stalled on quota, partial build abandoned), GitHub Copilot Agent (built final project; GPT-6 Luna), and Claude by Anthropic (planning, prompt drafting, review/audit). Bugs fixed: unsupported ACI ranks produced infinite prices (pooled/finite fallback); infinite tenor caused `OverflowError` (early validation); `fillna` rejected ndarray (aligned Series); calibration plot used stale schema (updated lookup); `price_from_yield` returned negative prices: accrued interest treated the remaining coupon fraction as elapsed time (needed its complement); extreme inputs also overflowed, so domain validation and finite-output checks were added. Tests and pipeline pass.
