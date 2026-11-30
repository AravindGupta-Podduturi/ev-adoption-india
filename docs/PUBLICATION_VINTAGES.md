# Publication vintages of the forecast inputs

A forecast made at the end of month *o* may use only values that were public by then. This register states, per input, what the evidence for the assumed release rule is. **Evidence levels:** *documented* = the publisher states the date or latency; *partly documented* = dates exist but the rule is ours; *assumed* = no publisher evidence, the sensitivity analysis (stage 14) bounds the consequence.

A limitation common to all inputs: the team downloaded each series once (Vahan and CPCB on 9 Oct 2026, NASA POWER 2022-2025 and Jan-Aug 2026 as described in `DATA_SOURCES.md`). The panel therefore holds the **latest vintage available at download**, not the values as first published. No archived real-time snapshots exist, so first-release values and later revisions cannot be separated. The rules below restrict *when* a value may be used; they cannot restore its first-release value.

| Input | Rule used in the paper | What the evidence says | Level |
|---|---|---|---|
| EV and total registrations (target) | Not used as a predictor at the same month; history up to the origin only | Vahan is a live dashboard that can be revised after posting; the full history was downloaded on 9 Oct 2026, so September 2026 (downloaded nine days after month end) may have been incomplete and October 2026 was a partial month (dropped) | documented (download date) |
| CPCB air quality (AQI, PM, NO2, SO2) | Month *m* usable at the end of month *m*+1 | Daily station values from the CAAQMS dashboard, downloaded 9 Oct 2026. The publication delay and later validation of CPCB values are not stated in the sources we hold | assumed (sensitivity: lag 0-3 months) |
| NASA POWER temperature and rainfall | Month *m* usable at the end of month *m*+1 | NASA states that the POWER archive "has a latency of 2-3 days for meteorological parameters" and that the GEOS-FP-IT daily data are generally ready within about two days (power.larc.nasa.gov, data FAQ and data-sources pages; accessed 28 Nov 2026). One month is therefore conservative. The same pages say MERRA-2 values are updated every several months, so values can be reprocessed after first release | documented latency (reprocessing not quantified) |
| Petrol and diesel prices (PPAC, metro cities) | Month *m* usable at the end of month *m*+1 | PPAC publishes the daily metro retail-price notice (files dated by day, e.g. 25.09.2026 and 18.11.2026 on ppac.gov.in), so a month's price is observable by month end; one month is conservative | partly documented |
| Public charging stations | Each snapshot usable from the month **after** its label month (Apr-2023, Mar-2024, Jan-2026, Sep-2026) | Actual publication dates: PIB 24 Mar 2023 (data as of 21 Mar), PIB 6 Feb 2024 (data as of 2 Feb), PIB 16 Dec 2025, Rajya Sabha reply 7 Aug 2026 (all-India total first cited in a Lok Sabha reply on 21 Jul 2026). Every snapshot was therefore public inside its label month, so "label + 1" is conservative by about one month; the variant "release = label month" tests this | documented dates |
| Charging definition | -- | Mar-2023 and Feb-2024: *operational* stations; Dec-2025: *installed in the last five years*; Aug-2026: *currently operational* (press report). Delhi and West Bengal Aug-2026 values are estimates (the annexure has not been read by the team). The series is not like-for-like | documented break |
| GSDP per capita | FY value usable 24 months after the FY starts | The values come from the **2026 editions** (MoSPI release of 17 Apr 2026 and the 2025-26 state economic surveys). The series is therefore a latest-vintage series used as if it had been available 24 months after each FY began; original, earlier estimates and their revisions are not recovered. The base year also changed (MoSPI new series, base 2022-23, from 27 Feb 2026) while state releases may still use older bases | assumed (sensitivity: lag 12 and 36; F1 without GSDP) |
| West Bengal e-rickshaw backlog | Assumption-based sensitivity treatment (three policies) | Evidence consistent with a backlog (stage 07); not officially verified | assumed |

## Source-vintage table (one row per source)
*Verified* = the date comes from the publisher or from the file itself; *assumed* = our rule, not stated by the publisher (bounded by stage 14).
Download dates are those recorded in `DATA_SOURCES.md`; where the team recorded none, the cell says so.

| Source | Observation period used | Publication date | Download date | Assumed availability in the forecasting layer | Source URL |
|---|---|---|---|---|---|
| Vahan registrations (target, history only) | Jan 2022 - Sep 2026 (Oct 2026 partial, dropped) | Live dashboard, no release date (not verified) | 9 Oct 2026 (verified) | Value for month *m* usable only for origins after *m*; never a same-month predictor | https://analytics.parivahan.gov.in/analytics/publicdashboard/vahan |
| CPCB CAAQMS air quality | Jan 2022 - Aug 2026 | Not stated by the source (assumed) | 9 Oct 2026 (verified) | End of month *m*+1 (assumed; stage 14 lag 0-3) | https://airquality.cpcb.gov.in/ccr/#/ |
| NASA POWER T2M, PRECTOTCORR | Jan 2022 - Aug 2026 | Daily latency 2-3 days (documented by NASA) | 2022-25 extract and Jan-Aug 2026 extract per `DATA_SOURCES.md`; reference date in report: 9 Nov 2026 | End of month *m*+1 (conservative vs 2-3 days) | https://power.larc.nasa.gov/ |
| PPAC metro petrol and diesel prices | Jan 2022 - Aug 2026 | Daily notices dated by day (partly verified) | Date not recorded separately (assumed with the 9 Oct 2026 batch) | End of month *m*+1 | https://ppac.gov.in |
| Charging snapshot, Mar 2023 | Data as of 21 Mar 2023 | 24 Mar 2023 (verified, PIB) | Not recorded | From Apr 2023 (label+1) | https://www.pib.gov.in/PressReleaseIframePage.aspx?PRID=1910392&reg=48&lang=2 |
| Charging snapshot, Feb 2024 | Data as of 2 Feb 2024 | 6 Feb 2024 (verified, PIB) | Not recorded | From Mar 2024 | https://www.pib.gov.in/PressReleaseIframePage.aspx?PRID=2003003&reg=48&lang=2 |
| Charging snapshot, Dec 2025 (installed in last five years) | Label Dec 2025 | 16 Dec 2025 (verified, PIB) | Not recorded | From Jan 2026 | https://www.pib.gov.in/PressReleasePage.aspx?PRID=2204635&reg=3&lang=1 |
| Charging snapshot, Aug 2026 (operational; Delhi and West Bengal estimated) | Label Aug 2026 | 7 Aug 2026 (verified, Rajya Sabha Q.2333) | Annexure not read by the team | From Sep 2026 | https://sansad.in/getFile/annex/271/AU2333_V2LOXS.pdf?source=pqars |
| GSDP per capita (gross, current prices) | FY 2022-23 to 2025-26 (2026-27 projected, never used) | MoSPI release 17 Apr 2026 and state surveys 2025-26 (verified editions) | Not recorded | 24 months after FY start (assumed; stage 14 lag 12 and 36) | https://esankhyiki.mospi.gov.in |
| West Bengal e-rickshaw backlog (sensitivity only) | Nov 2025 - Feb 2026 | 9 Feb 2026 press report (verified date; content not verified) | Not recorded | Not a data series; three assumption-based policies | https://emobilityplus.com/2026/02/09/west-bengal-e-rickshaw-drive-uncovers-hidden-ev-fleet-in-india |

Cells reading "Not recorded" are gaps in the team's own records and should be filled from the team's download logs before submission if they exist.

## Additional checks (stage 15)
* **Flagged West Bengal months included** (504 forecasts): top-3 MAE 2.23 vs 1.94 excluded; naive 2.68 vs 2.35; SARIMA 2.18 vs 1.93; local linear trend 2.48 vs 2.24. Rankings against naive are unchanged. The 80% interval coverage of the primary ensemble falls from 80.4% to 77.0% (scaled) and from 75.2% to 72.0% (per-horizon) when those months are scored.
* **Local linear trend by horizon** (flagged excluded): MAE minus naive MAE is +0.17 pp at one month and -0.10, -0.08, -0.24, -0.29, -0.11 pp at horizons 2-6, so it beats naive at the longer horizons and loses at one month; SARIMA is better than both at every horizon from 2 up. Its own 80% intervals cover 76.7% (scaled) and 75.8% (per-horizon), with no horizon above 85%.
* Tables: `outputs/tables/15_*.csv`.

## Consequence for the conclusions
Stage 14 re-runs Ridge, LightGBM and XGBoost with covariates at four rolling origins (Jun-2025, Sep-2025, Dec-2025, Mar-2026; targets to Sep-2026; flagged West Bengal months excluded) under ten vintage and data rules. Entries are the change in MAE relative to the same models on history only (F0), in percentage points, **mean of the three models; negative would mean the covariates help**. Only the vintage inputs change between rows; the primary ensemble uses no covariates and is not affected by any row.

| Rule | What changes | F1 - F0 | F2 - F0 |
|---|---|---|---|
| base (as in the paper) | monthly lag 1; charging release = label+1; GSDP 24 months | +0.06 | +0.10 |
| monthly lag 0 | monthly covariates visible at month end (optimistic) | +0.08 | +0.07 |
| monthly lag 2 | monthly covariates visible 2 months later | +0.10 | +0.15 |
| monthly lag 3 | monthly covariates visible 3 months later (conservative) | +0.12 | +0.16 |
| charging release = label month | charging visible one month earlier | +0.06 | +0.10 |
| charging release = label+4 | charging visible three months later | +0.06 | +0.13 |
| GSDP lag 12 | GSDP visible 12 months after FY start | +0.06 | +0.08 |
| GSDP lag 36 | GSDP visible 36 months after FY start | +0.06 | +0.27 |
| charging: operational-definition snapshots only | drops the 'installed in last five years' and Aug-2026 snapshots | +0.06 | +0.09 |
| charging: no estimated values | drops snapshot rows flagged approximate | +0.06 | +0.10 |

**Reading.** Under every rule the covariates raise forecast error on average (F2 - F0 between +0.07 and +0.27 pp). Only one of the three models under one rule (operational-definition charging snapshots only) comes out marginally better than its history-only version (-0.003 pp), which is negligible. The conclusion that covariates add no forecast accuracy therefore does not depend on the assumed release dates, on the GSDP lag, or on which charging snapshots are used. This does not remove the first-release problem: all values are latest-vintage, so real-time revisions are not represented.
