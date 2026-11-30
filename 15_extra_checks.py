"""
15_extra_checks.py -- three robustness checks added for the final submission (reported as run, favourable or not)
==============================================================================================================
(a) Flagged West Bengal months INCLUDED: rolling-origin MAE/RMSE (504 forecasts instead of 480) for the main models, and 80% interval
    coverage/width of the primary ensemble with flagged months included in the scored targets (and, separately, in the calibration errors).
(b) Local linear trend (exploratory): MAE and RMSE by horizon against naive, and calibration of its own 80% intervals (same two methods,
    errors realised by each origin only). No specification tuning: the single pre-declared specification is used.
Run from the project root after stage 04.
"""
from common import *
from forecast_engine import HEADLINE, interval_quantiles

PATH = TAB_DIR / "04_rolling_origin_predictions.csv"
ev = pd.read_csv(PATH, parse_dates=["date"])
LLT = "Local linear trend (state space)"
MODELS = ["Naive (last value)", "SARIMA", "ETS", HEADLINE, "Ensemble-F0 pool (equal weights)", "SARIMA-avg4 (all specs averaged)", LLT]
te = ev[ev.period == "test"]

# (a1) accuracy with and without the flagged months
rows = []
for name, d in [("flagged WB months excluded", te[te.flag == 0]), ("flagged WB months included", te)]:
    for m in MODELS:
        g = d[d.model == m]; err = g.y_pred - g.y_true
        rows.append({"sample": name, "model": m, "n": len(g), "MAE_pp": 100 * err.abs().mean(), "RMSE_pp": 100 * np.sqrt((err ** 2).mean())})
acc = pd.DataFrame(rows).round(3); print(acc.to_string(index=False)); save_table(acc, "15_accuracy_with_and_without_flagged")

# (b1) LLT vs naive by horizon (MAE, RMSE; flagged excluded as in the main tests)
rows = []
d = te[te.flag == 0]
for h, gh in d.groupby("h"):
    r = {"h": h}
    for lab, m in [("naive", "Naive (last value)"), ("SARIMA", "SARIMA"), ("LLT", LLT)]:
        g = gh[gh.model == m]; err = g.y_pred - g.y_true
        r[f"MAE_{lab}"] = 100 * err.abs().mean(); r[f"RMSE_{lab}"] = 100 * np.sqrt((err ** 2).mean())
    rows.append(r)
hz = pd.DataFrame(rows).round(3); hz["LLT_minus_naive_MAE"] = (hz.MAE_LLT - hz.MAE_naive).round(3)
print("\nLLT by horizon:\n", hz.to_string(index=False)); save_table(hz, "15_llt_by_horizon")

# (a2)+(b2) interval coverage: model x method x scoring sample x calibration sample
rows = []
for model in [HEADLINE, LLT]:
    e = te[te.model == model]
    for o, g in e.groupby("o"):
        for method in ["per_horizon", "scaled"]:
            for calib_inc in [False, True]:
                q = interval_quantiles(PATH, o, model, method=method, include_flagged=calib_inc)
                m = g.merge(q[["q10", "q90"]], left_on="h", right_index=True, how="left"); m = m[m.q10.notna()]
                lo, hi = m.y_pred * np.exp(m.q10), m.y_pred * np.exp(m.q90)
                rows.append(pd.DataFrame({"model": model, "method": method, "calibration_errors_include_flagged": calib_inc, "h": m.h.values, "flag": m.flag.values,
                                          "covered": ((m.y_true >= lo) & (m.y_true <= hi)).values, "width_pp": (100 * (hi - lo)).values}))
c = pd.concat(rows)
out = []
for scope, sub in [("scored: flagged excluded", c[c.flag == 0]), ("scored: flagged included", c)]:
    t = sub.groupby(["model", "method", "calibration_errors_include_flagged"]).agg(coverage=("covered", "mean"), width_pp=("width_pp", "mean"), n=("covered", "size")).round(3).reset_index()
    t.insert(0, "scope", scope); out.append(t)
cov = pd.concat(out); print("\nOverall interval coverage:\n", cov.to_string(index=False)); save_table(cov, "15_interval_coverage_robustness")
bh = c[(c.flag == 0) & (~c.calibration_errors_include_flagged)].groupby(["model", "method", "h"]).agg(coverage=("covered", "mean"), width_pp=("width_pp", "mean")).round(3).reset_index()
print("\nBy horizon (flagged excluded):\n", bh.to_string(index=False)); save_table(bh, "15_interval_coverage_by_horizon_both_models")
save_json({"accuracy": acc.to_dict(orient="records"), "llt_by_horizon": hz.to_dict(orient="records")}, "15_summary")
