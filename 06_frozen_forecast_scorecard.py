"""
06_frozen_forecast_scorecard.py -- score FROZEN forecast files against the actuals that arrived afterwards
==========================================================================================================
Every forecast file in data/ is listed in data/frozen_forecasts_registry.csv with its SHA-256 and its EARLIEST AUDITABLE TIMESTAMP (the git commit
time of the first push; the date in the file name is not independently auditable). Each scored target month is classified:

  retrospective : the target month had ended before the earliest auditable timestamp (the outcome already existed, whatever the file name says)
  in progress   : the auditable timestamp falls inside the target month
  prospective   : the target month started after the auditable timestamp

Only 'prospective' rows are a genuine out-of-sample check. Retrospective rows are reported as a reproducibility check only.
Stage 05 freezes its forecast once per (data cut-off, headline model) and never overwrites; register every new file with `python 06_frozen_forecast_scorecard.py --register`.
Run from the project root:  python 06_frozen_forecast_scorecard.py [--register]
"""
import hashlib, sys
from common import *

REG_PATH = BASE_DIR / "data" / "frozen_forecasts_registry.csv"
files = sorted((BASE_DIR / "data").glob("frozen_forecasts_made_*.csv"))
if "--register" in sys.argv:
    reg = pd.read_csv(REG_PATH)
    for p in files:
        if p.name not in set(reg.file):
            print(f"NOT REGISTERED: {p.name} -- add its row (with the git commit time of its first push) to {REG_PATH.name}")
reg = pd.read_csv(REG_PATH).set_index("file")
raw = load_data(complete=False)
actual = raw[["state", "date", TARGET]].assign(actual=lambda d: 100 * d[TARGET]).drop(columns=TARGET)
summary, rows_all = {}, []
for path in files:
    frozen = pd.read_csv(path, parse_dates=["date"])
    if path.name not in reg.index:
        print(f"\n{path.name}: not in the registry, treated as unauditable (all months retrospective)"); stamp = pd.Timestamp("2200-01-01", tz="UTC")
    else:
        try:
            stamp = pd.Timestamp(reg.loc[path.name, "earliest_auditable_timestamp"])
        except Exception:
            print(f"\n{path.name}: earliest_auditable_timestamp is not filled in yet (push the file and record the commit time); all months treated as unaudited"); stamp = pd.Timestamp("2200-01-01", tz="UTC")
        if hashlib.sha256(path.read_bytes()).hexdigest() != reg.loc[path.name, "sha256"]:
            raise SystemExit(f"{path.name}: SHA-256 differs from the registry -- a frozen file must never change")
    st = stamp.tz_convert(None) if stamp.tzinfo else stamp
    stamp_naive = st.tz_localize(None) if getattr(st, "tzinfo", None) else st
    frozen["class"] = np.where(frozen.date.dt.to_period("M").dt.end_time < stamp_naive, "retrospective",
                               np.where(frozen.date > stamp_naive, "prospective", "in progress"))
    f = frozen.merge(actual, on=["state", "date"], how="inner")
    print(f"\nFrozen file: {path.name} | targets {frozen.date.min():%b-%Y}..{frozen.date.max():%b-%Y} | earliest auditable timestamp {stamp:%Y-%m-%d %H:%M} | actuals through {DATA_CUTOFF:%b-%Y}")
    print("  months by class:", frozen.groupby("class").date.nunique().to_dict())
    if f.empty:
        print("  no frozen month has a verified actual yet"); summary[path.name] = {"scored_months": 0}; continue
    cols = [c for c in ["Headline", "Pool (equal weights)", "SARIMA", "ETS", "XGBoost-F0"] if c in f.columns]
    for (pol, cl), g in f.groupby(["policy", "class"]):
        r = {c: (g[c] - g.actual).abs().mean() for c in cols}; r["80% interval coverage %"] = 100 * ((g.actual >= g.lo80) & (g.actual <= g.hi80)).mean(); r["n forecasts"] = len(g)
        rows_all.append({"file": path.name, "policy": pol, "class": cl, **r})
    summary[path.name] = {"scored_months": int(f.date.nunique()), "classes_scored": sorted(f["class"].unique().tolist())}
out = pd.DataFrame(rows_all)
if len(out):
    print("\n", out.round(2).to_string(index=False)); save_table(out.round(3), "06_frozen_forecast_scorecard", index=False)
save_json(summary, "06_summary")
