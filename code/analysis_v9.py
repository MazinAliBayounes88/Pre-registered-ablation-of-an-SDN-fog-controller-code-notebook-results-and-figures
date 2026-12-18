"""
analysis_v9.py -- v9 additions to the mechanical evaluation (V9_PREREG.md). Everything v8 does is reused unchanged
(analysis_v8.py); this file adds H3b (real-timestamp arm, windows as units), H6 (standalone forecast on held-out real days),
the TITLE RULE and the report for the v9 files. The verdicts are computed by fixed rules; nothing is tuned.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

import analysis_v8 as a8
from analysis_v8 import *            # noqa: F401,F403  (load, descriptive, h1..h5, plots, forecast helpers ...)
from statistical_analysis import paired_by_cell


def real_window_of_seed(seed, W):
    """seed -> test window id; identical to real_series.RealBank.window_index for evaluation seeds."""
    return (np.asarray(seed, dtype=int) - 1001) % int(W)


def h3b_real(real_df, W, h6=None, lag_label="control_lag=1"):
    """S5 vs S7 and vs S4 on REAL traffic, windows as the unit of analysis (seeds sharing a window are averaged)."""
    d = real_df.copy()
    d["window"] = real_window_of_seed(d["seed"], W)
    agg = (d.groupby(["system", "num_devices", "scenario", "window"], as_index=False)["edp_pw"].mean()
             .rename(columns={"window": "seed"}))
    t57 = paired_by_cell(agg, "edp_pw", pairs=[("system7_ma_forecast_ppo", "system5_lstm_xgboost_ppo")])
    t54 = paired_by_cell(agg, "edp_pw", pairs=[("system4_xgboost_ppo", "system5_lstm_xgboost_ppo")])
    n57 = a8._count(t57, sign=-1) if not t57.empty else 0
    n54 = a8._count(t54, sign=-1) if not t54.empty else 0
    n_cells = int(min(len(t57), len(t54))) if (len(t57) and len(t54)) else 0
    # report-only (no decision weight): same counts with the Holm-corrected Wilcoxon p, EDP being heavy-tailed
    w57 = a8._count(t57, col="p_wilcoxon_holm", sign=-1) if not t57.empty else 0
    w54 = a8._count(t54, col="p_wilcoxon_holm", sign=-1) if not t54.empty else 0
    s5 = d[d["system"] == "system5_lstm_xgboost_ppo"]
    mape_l, mape_m = (float(s5["mape_lstm"].mean()), float(s5["mape_movavg"].mean())) if len(s5) else (np.nan, np.nan)
    h6_ok = (h6 is not None) and str(h6.get("verdict", "")).startswith("SUPPORTED")
    if W < 12:
        verdict = f"UNDERPOWERED ({W} test windows < 12): no title claim can rest on it"
    elif n57 >= 9 and n54 >= 9 and h6_ok:
        verdict = "SUPPORTED"
    else:
        reason = "" if h6_ok else (" (H6 not supported)" if h6 is not None else " (H6 not available)")
        verdict = "NOT SUPPORTED" + reason
    res = {"hypothesis": f"H3b predictive on REAL traffic ({lag_label}, windows as units)",
           "rule": "S5 better than S7 and than S4 in >=9/12 cells (Holm p_t<0.05) AND H6 supported AND >=12 test windows",
           "observed": f"S5<S7 in {n57}/{n_cells}; S5<S4 in {n54}/{n_cells} (Holm t); report-only Holm-Wilcoxon: {w57}/{n_cells} and {w54}/{n_cells}; windows W={W}; in-run MAPE LSTM {mape_l:.2f}% vs MA {mape_m:.2f}%",
           "verdict": verdict}
    return res, pd.concat([t57.assign(cmp="S5 vs S7"), t54.assign(cmp="S5 vs S4")], ignore_index=True)


def h6_row(h6):
    if h6 is None:
        return {"hypothesis": "H6 forecast on held-out real days", "rule": "LSTM MAPE < MA(10) MAPE: median paired diff < 0, Wilcoxon p < 0.05, >= 5 windows",
                "observed": "standalone forecast evaluation not available", "verdict": "NOT TESTED"}
    return {"hypothesis": "H6 forecast on held-out real days",
            "rule": "LSTM MAPE < MA(10) MAPE: median paired diff < 0, Wilcoxon p < 0.05, >= 5 windows",
            "observed": (f"{h6['n_windows']} windows; median MAPE LSTM {h6['median_mape_lstm']:.2f}% vs MA(10) {h6['median_mape_ma10']:.2f}% "
                         f"vs persistence {h6['median_mape_persistence']:.2f}%; median paired diff {h6['median_paired_diff_lstm_minus_ma']:.3f}; "
                         f"Wilcoxon p={h6['p_wilcoxon']:.3g}"),
            "verdict": h6["verdict"]}


def title_row(h3b, h6):
    ok = str(h3b["verdict"]).startswith("SUPPORTED") and (h6 is not None) and str(h6.get("verdict", "")).startswith("SUPPORTED")
    return {"hypothesis": "TITLE RULE ('Predictive')", "rule": "keep 'Predictive' only if H3b AND H6 are supported",
            "observed": f"H3b: {h3b['verdict']} | H6: {None if h6 is None else h6.get('verdict')}",
            "verdict": "KEEP 'Predictive'" if ok else "REMOVE 'Predictive' from the title"}


def full_report_v9(res_dir, suffix="_v9", out_dir=None, h6=None):
    """v8 report on the v9 files + H3b + H6 + TITLE RULE. h6 = dict returned by standalone_eval_v9.lstm_forecast_eval."""
    out_dir = out_dir or os.path.join(res_dir, f"analysis{suffix}")
    hyp, tabs, data = a8.full_report(res_dir, suffix=suffix, out_dir=out_dir)
    hyp = hyp.copy()
    hyp["hypothesis"] = hyp["hypothesis"].str.replace(r"^H3 predictive \(control_lag=1\)$",
                                                       "H3 predictive (control_lag=1) [synthetic AR traffic; v8's test]", regex=True)
    p = lambda n: os.path.join(res_dir, f"{n}{suffix}.csv")
    rows = []
    h3b = {"hypothesis": "H3b predictive on REAL traffic", "rule": "see V9_PREREG.md", "observed": "no real-arm results found",
           "verdict": "NOT TESTED"}
    if os.path.exists(p("real_results")) and os.path.exists(p("real_windows")):
        real = pd.read_csv(p("real_results"))
        real = real[real["sweep"] == "real_lag1"] if "sweep" in real.columns else real
        W = len(pd.read_csv(p("real_windows")))
        h3b, t = h3b_real(real, W, h6)
        tabs["H3b"] = t
        data["real"] = real
    rows += [h3b, h6_row(h6), title_row(h3b, h6)]
    hyp = pd.concat([hyp, pd.DataFrame(rows)], ignore_index=True)
    hyp.to_csv(os.path.join(out_dir, "hypotheses_verdicts.csv"), index=False)
    if "H3b" in tabs:
        tabs["H3b"].to_csv(os.path.join(out_dir, "H3b_table.csv"), index=False)
    return hyp, tabs, data
