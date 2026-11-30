# Local-linear-trend state-space model: specification declared before it was run

**Declared:** 2026-11-28, before any forecast from this model was computed.
**Origin of the idea:** a reviewer recommended it after the E2 backtest result was known, so it is an *addition made after earlier results*. What is pre-declared here is its **specification and the rule that it is reported whatever the outcome**. It is not part of the pre-declared top-3 ensemble, the exploratory pool or any model selection; ensemble membership is fixed by `outputs/tables/04_ensemble_membership.json` and is not recomputed.

## Specification
* Series: log of the EV-share series of one state, fitted separately per state (no covariates, no pooling).
* Components: stochastic local level, stochastic local slope (local linear trend), deterministic monthly seasonal (12 dummies), Gaussian irregular term.
* Estimation: maximum likelihood (statsmodels `UnobservedComponents`, default optimiser), using only data up to the forecast origin.
* Forecast: 1..6 steps ahead on the log scale, back-transformed with `exp`.
* No tuning, no variant search. If the optimiser fails at an origin the model falls back to the last observed value (naive) and the number of fallbacks is reported.
* Intervals: not used for this model.

## Evaluation (same protocols as every other model)
* **E1** rolling origin, targets Jan-2025..Sep-2026, h = 1..6, flagged West Bengal months excluded.
* **E2** fixed origin Mar-2026, targets Apr..Sep 2026.
* Comparators: naive, SARIMA, ETS, primary top-3 ensemble. Paired block bootstrap as for the other models.

## Reporting rule
The result goes into the master results table and the report with status **"exploratory: specification pre-declared, added after earlier results"**, even if it does not beat naive or the primary ensemble. It does not replace the primary model.
