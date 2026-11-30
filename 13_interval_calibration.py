"""
13_interval_calibration.py -- horizon-specific coverage of the 80% intervals for the primary (pre-declared top-3) ensemble
==========================================================================================================================
Three ways of turning past forecast errors into an 80% interval, all using ONLY errors realised by each forecast origin:
  per_horizon : each horizon's own empirical 10/90% log-error quantiles (the original method)
  sqrt_h      : errors pooled across horizons after dividing by sqrt(h), quantiles re-scaled by sqrt(h)   (rigid growth rule)
  scaled      : pooled errors divided by h**p with p estimated from past errors (adopted for the final forecasts)
Disclosure: `scaled` was written after the coverage of `per_horizon` (75% overall, 60% at h=6) and `sqrt_h` (81%, but 70% at h=1) had been
seen on the same rolling test, so its test coverage is not an independent confirmation; the exponent itself is estimated without test outcomes.
Evaluated on E1 (rolling origin, flagged WB months excluded) and on the E2 backtest origin.   Run from the project root.
"""
from common import *
from forecast_engine import HEADLINE, interval_quantiles, _log_errors

PATH = TAB_DIR / "04_rolling_origin_predictions.csv"
ev = pd.read_csv(PATH, parse_dates=["date"])
e = ev[(ev.model == HEADLINE) & (ev.period == "test") & (ev.flag == 0)].copy()
rows = []
for o, g in e.groupby("o"):
    past = _log_errors(PATH, o, HEADLINE)
    for method in ["per_horizon", "sqrt_h", "scaled"]:
        if method == "sqrt_h":
            sc = past.log_err / np.sqrt(past.h); lo, hi = np.quantile(sc, .1), np.quantile(sc, .9)
            q = pd.DataFrame({"q10": lo * np.sqrt(np.arange(1, 7)), "q90": hi * np.sqrt(np.arange(1, 7))}, index=pd.Index(range(1, 7), name="h"))
        else:
            q = interval_quantiles(PATH, o, HEADLINE, method=method)
        m = g.merge(q[["q10", "q90"]], left_on="h", right_index=True, how="left")
        ok = m.q10.notna()
        m = m[ok]
        lo_, hi_ = m.y_pred * np.exp(m.q10), m.y_pred * np.exp(m.q90)
        rows.append(pd.DataFrame({"method": method, "h": m.h.values, "covered": ((m.y_true >= lo_) & (m.y_true <= hi_)).values, "width_pp": (100 * (hi_ - lo_)).values}))
d = pd.concat(rows)
by_h = d.groupby(["method", "h"]).agg(coverage=("covered", "mean"), width_pp=("width_pp", "mean")).round(3).unstack("method")
overall = d.groupby("method").agg(coverage=("covered", "mean"), width_pp=("width_pp", "mean"), n=("covered", "size")).round(3)
print("E1 coverage of the nominal-80% interval by horizon:\n", by_h.to_string()); print("\nOverall:\n", overall.to_string())
save_table(by_h, "13_interval_coverage_by_horizon_and_method"); save_table(overall, "13_interval_coverage_overall")

# E2 origin: coverage of the two candidate methods on the 24 backtest forecasts
bt = pd.read_csv(TAB_DIR / "10_backtest_forecasts.csv", parse_dates=["date"])
bt = bt[(bt.policy == "as_reported") & (bt.model == HEADLINE)]
o2 = int(pd.read_csv(TAB_DIR / "04_rolling_origin_predictions.csv").pipe(lambda x: x[x.date == "2026-03-01"]).t.iloc[0])
out = {}
for method in ["per_horizon", "scaled"]:
    q = interval_quantiles(PATH, o2, HEADLINE, method=method)
    m = bt.merge(q[["q10", "q90"]], left_on="h", right_index=True)
    lo_, hi_ = m.y_pred * np.exp(m.q10), m.y_pred * np.exp(m.q90)
    out[method] = {"covered": int(((m.y_true >= lo_) & (m.y_true <= hi_)).sum()), "n": int(len(m)), "mean_width_pp": float(100 * (hi_ - lo_).mean())}
print("\nE2 (origin Mar-2026):", out)
save_json({"E1_overall": overall.to_dict(orient="index"), "E2": out}, "13_summary")
