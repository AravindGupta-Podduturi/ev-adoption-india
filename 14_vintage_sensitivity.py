"""
14_vintage_sensitivity.py -- do the conclusions depend on the ASSUMED publication vintages and on the charging data?
====================================================================================================================
The release dates of the covariates are assumptions (docs/PUBLICATION_VINTAGES.md says which are evidenced and which are not).
This stage re-runs the covariate-using machine-learning models (Ridge, LightGBM, XGBoost; F1 and F2) at four rolling origins
(Jun-2025, Sep-2025, Dec-2025, Mar-2026; targets up to Sep-2026; flagged West Bengal months excluded) under alternative vintage and data rules, and reports for each
rule the covariate effect  MAE(F2) - MAE(F0)  and  MAE(F1) - MAE(F0)  (negative = covariates help).  Only the vintage inputs change;
tuning, seeds and targets are identical, tuning uses pre-origin data only, and the F0 models do not use covariates so they do not move.
The primary ensemble (F0 members) is therefore unaffected by any of these rules.
Run from the project root:  python 14_vintage_sensitivity.py     (about 8-10 minutes)
"""
import vintage
from common import *
from forecast_engine import run_origin, apply_policy
from vintage import build_vintage_panel, backlog_adjusted_rate

df = load_data(complete=False)
protocol = json.loads((TAB_DIR / "02_selected_features_and_protocol.json").read_text())
SEL = protocol["selected_drivers"]
EXOG_F1 = [c for c in SEL if c not in ("charging_stations", "nsdp_per_capita")]
EXOG_F2 = EXOG_F1 + [c for c in ("charging_stations", "nsdp_per_capita") if c in SEL]
N_T = int(df.t.max() + 1)
DATES = df[df.state == STATES[0]].sort_values("t").date.to_numpy()
Y_RAW = {s: df[df.state == s].sort_values("t")[TARGET].to_numpy() for s in STATES}
adj, _ = backlog_adjusted_rate(df)
Y = apply_policy(df, Y_RAW, "as_reported", adj)
ORIGINS = [int(df.loc[df.date == pd.Timestamp(m), "t"].iloc[0]) for m in ["2025-06-01", "2025-09-01", "2025-12-01", "2026-03-01"]]
SNAP0, MLAG0, GLAG0 = vintage.charging_snapshots, vintage.MONTHLY_LAG, vintage.NSDP_LAG_MONTHS


def snaps_variant(shift=0, drop_labels=(), drop_approx=False):
    def f(raw=None):
        t = SNAP0(raw).copy()
        t["assumed_release_month"] = t.assumed_release_month + pd.DateOffset(months=shift)
        if drop_labels: t = t[~t.label_month.isin(pd.to_datetime(list(drop_labels)))]
        if drop_approx: t = t[t.approximate == 0]
        return t
    return f


CONFIGS = {   # name: (monthly lag, charging snapshot function, GSDP lag in months, description)
    "base (as in the paper)": (1, snaps_variant(), 24, "monthly lag 1; charging release = label+1; GSDP 24 months"),
    "monthly lag 0": (0, snaps_variant(), 24, "monthly covariates visible at month end (optimistic)"),
    "monthly lag 2": (2, snaps_variant(), 24, "monthly covariates visible 2 months later"),
    "monthly lag 3": (3, snaps_variant(), 24, "monthly covariates visible 3 months later (conservative)"),
    "charging release = label month": (1, snaps_variant(-1), 24, "charging visible one month earlier"),
    "charging release = label+4": (1, snaps_variant(3), 24, "charging visible three months later"),
    "GSDP lag 12": (1, snaps_variant(), 12, "GSDP visible 12 months after FY start"),
    "GSDP lag 36": (1, snaps_variant(), 36, "GSDP visible 36 months after FY start"),
    "charging: operational-definition snapshots only": (1, snaps_variant(drop_labels=["2025-12-01", "2026-08-01"]), 24, "drops the 'installed in last five years' and Aug-2026 snapshots"),
    "charging: no estimated values": (1, snaps_variant(drop_approx=True), 24, "drops snapshot rows flagged approximate"),
}


def mae_table(f):
    t = pd.DataFrame([{"state": s, "t": t, "y_true": Y_RAW[s][t]} for s in STATES for t in range(min(ORIGINS) + 1, N_T)])
    m = f.merge(t, on=["state", "t"])
    m["flag"] = m.apply(lambda r: int(r.state == ANOMALY_STATE and ANOMALY_START <= r.date <= ANOMALY_END), axis=1)
    m = m[m.flag == 0]
    m["ae"] = (m.y_true - m.y_pred).abs()
    return m


# F0 reference (does not depend on any vintage rule): computed once
vp0 = build_vintage_panel(df)
EX0 = {s: vp0[vp0.state == s].reset_index(drop=True)[EXOG_F2] for s in STATES}
ref = pd.concat([run_origin(o, Y, EX0, {"F0": []}, DATES, verbose=False).assign(o=o) for o in ORIGINS], ignore_index=True)
ref = mae_table(ref[ref.model.isin(["Ridge-F0", "LightGBM-F0", "XGBoost-F0"])])
base_f0 = {m: 100 * g.ae.mean() for m, g in ref.groupby("model")}
print("F0 reference MAE (pp):", {k: round(v, 3) for k, v in base_f0.items()}, flush=True)

rows = []
for name, (mlag, snaps, glag, desc) in CONFIGS.items():
    vintage.MONTHLY_LAG, vintage.NSDP_LAG_MONTHS, vintage.charging_snapshots = mlag, glag, snaps
    vp = build_vintage_panel(df)
    EX = {s: vp[vp.state == s].reset_index(drop=True)[EXOG_F2] for s in STATES}
    f = pd.concat([run_origin(o, Y, EX, {"F1": EXOG_F1, "F2": EXOG_F2}, DATES, verbose=False).assign(o=o) for o in ORIGINS], ignore_index=True)
    m = mae_table(f[f.model.str.endswith(("-F1", "-F2")) & f.model.str.startswith(("Ridge", "LightGBM", "XGBoost"))])
    rec = {"rule": name, "description": desc, "n_forecasts_per_model": int(len(m) / m.model.nunique())}
    for fs in ("F1", "F2"):
        ds = [100 * m[m.model == f"{a}-{fs}"].ae.mean() - base_f0[f"{a}-F0"] for a in ("Ridge", "LightGBM", "XGBoost")]
        rec[f"{fs}-F0_mean_over_3_models_pp"] = float(np.mean(ds)); rec[f"{fs}-F0_best_of_3_pp"] = float(np.min(ds))
    rows.append(rec); print(f"  {name}: F2-F0 = {rec['F2-F0_mean_over_3_models_pp']:+.3f} pp (best of 3 {rec['F2-F0_best_of_3_pp']:+.3f}); F1-F0 = {rec['F1-F0_mean_over_3_models_pp']:+.3f}", flush=True)
vintage.MONTHLY_LAG, vintage.NSDP_LAG_MONTHS, vintage.charging_snapshots = MLAG0, GLAG0, SNAP0
out = pd.DataFrame(rows)
save_table(out.round(4), "14_vintage_sensitivity", index=False)
save_json({"origins": [str(pd.Timestamp(DATES[o]).date()) for o in ORIGINS], "F0_reference_MAE_pp": base_f0, "rules_where_at_least_one_F2_model_beats_F0": out.loc[out["F2-F0_best_of_3_pp"] < 0, "rule"].tolist(),
           "rules_where_mean_F2_beats_F0": out.loc[out["F2-F0_mean_over_3_models_pp"] < 0, "rule"].tolist()}, "14_summary")
print(out[["rule", "F1-F0_mean_over_3_models_pp", "F2-F0_mean_over_3_models_pp"]].round(3).to_string(index=False))
