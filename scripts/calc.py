"""Recompute every number quoted in the paper from the frozen v9 result files (see results/frozen_v9/SNAPSHOT_MANIFEST.json for their SHA-256).
Writes <out>/*.csv and <out>/nums.json. Path B numbers are NOT computed here: they were transcribed from the notebook output (see results/pathb/README.md).
Usage: python scripts/calc.py [--results DIR] [--out DIR]"""
import json, os, numpy as np, pandas as pd

import argparse, pathlib
_ap = argparse.ArgumentParser(description="Recompute every table/number used in the paper from the frozen v9 result files.")
_root = pathlib.Path(__file__).resolve().parents[1]
_ap.add_argument("--results", default=str(_root / "results" / "frozen_v9" / "results"), help="folder with all_results_v9.csv and the other frozen files")
_ap.add_argument("--out", default=str(_root / "results" / "tables"), help="where to write the tables and nums.json")
_a = _ap.parse_args()
S, OUT = _a.results, _a.out
os.makedirs(OUT, exist_ok=True)
import re
class _SN(dict):
    def __missing__(self, k):
        m = re.match(r"system(\d+b?)", str(k)); return "S" + m.group(1) if m else str(k)
SN = _SN()
_f = lambda s: s
SCN = ["normal", "critical_health", "ddos"]
N = {}

a = pd.read_csv(f"{S}/all_results_v9.csv")
a["S"] = a.system.map(lambda x: SN[x]); SYS = sorted(a.S.unique(), key=lambda z:(int(re.sub("[^0-9]","",z)), z)); print(SYS)
assert len(a) == 2880 and a.groupby("S").size().eq(360).all()
N["main_rows"] = int(len(a))

# ---- energy: per scenario (mean over scales and seeds) and saving vs S1 (cell-wise means then averaged over scales) ----
cell = a.groupby(["S", "scenario", "num_devices"])[["energy_joules", "edp", "edp_pw", "overloaded_fraction", "benign_goodput",
                                                    "attack_pass_rate", "benign_block_rate", "energy_per_benign_kpkt_j", "mean_active_nodes"]].mean().reset_index()
cell.to_csv(f"{OUT}/main_cell_means.csv", index=False)
e = cell.pivot_table(index=["scenario", "num_devices"], columns="S", values="energy_joules")
sav = (e.div(e["S1"], axis=0) - 1) * 100
sav_sc = sav.groupby("scenario").mean()           # mean over scales of the per-scale % change
sav_all = sav.mean()
sav.round(2).to_csv(f"{OUT}/energy_saving_vs_S1_by_cell.csv")
N["energy_saving_vs_S1_pct_by_scenario"] = {s: {sc: round(float(sav_sc.loc[sc, s]), 1) for sc in SCN} for s in ["S2", "S3", "S4", "S4b", "S5", "S6", "S7"]}
N["energy_saving_vs_S1_pct_mean_all"] = {s: round(float(sav_all[s]), 1) for s in ["S2", "S3", "S4", "S4b", "S5", "S6", "S7"]}
N["energy_saving_vs_S1_pct_by_scale_S4"] = {int(k): round(float(v), 1) for k, v in sav["S4"].groupby("num_devices").mean().items()}
N["energy_saving_vs_S1_pct_by_scale_S5"] = {int(k): round(float(v), 1) for k, v in sav["S5"].groupby("num_devices").mean().items()}
N["energy_S4_400_by_scenario"] = {sc: round(float(sav.loc[(sc, 400), "S4"]), 2) for sc in SCN}
N["energy_mean_J"] = {s: round(float(a[a.S == s].energy_joules.mean()), 0) for s in SYS}

# ---- EDP: legacy edp and packet-weighted edp_pw by system x scenario (mean over scales/seeds) ----
for col in ["edp", "edp_pw"]:
    t = a.groupby(["S", "scenario"])[col].mean().unstack()
    N[f"{col}_by_system_scenario"] = {s: {sc: round(float(t.loc[s, sc]), 3) for sc in SCN} for s in SYS}
# per-scale EDP_pw for S1,S4,S5,S6,S7 (explains the 100-device issue)
t = a.groupby(["S", "scenario", "num_devices"]).edp_pw.mean()
N["edp_pw_by_scale"] = {s: {sc: {int(n): round(float(t.loc[(s, sc, n)]), 3) for n in [50, 100, 200, 400]} for sc in SCN} for s in ["S1", "S4", "S5", "S6", "S7"]}
# overloaded fraction, attack pass (DDoS only), benign block
N["overloaded_fraction_pct"] = {s: round(100 * float(a[a.S == s].overloaded_fraction.mean()), 3) for s in SYS}
N["attack_pass_ddos_pct"] = {s: round(100 * float(a[(a.S == s) & (a.scenario == "ddos")].attack_pass_rate.mean()), 2) for s in SYS}
N["benign_block_pct_ddos"] = {s: round(100 * float(a[(a.S == s) & (a.scenario == "ddos")].benign_block_rate.mean()), 5) for s in SYS}
N["goodput_pct"] = {s: round(100 * float(a[a.S == s].benign_goodput.mean()), 3) for s in SYS}
N["mean_active_nodes"] = {s: {sc: round(float(a[(a.S == s) & (a.scenario == sc)].mean_active_nodes.mean()), 2) for sc in SCN} for s in SYS}

# ---- paired energy comparisons with per-cell t-test counts (cells where S4/S5 saves vs S1, 12 cells) ----
from scipy import stats
pair = {}
for x, y in [("S4", "S1"), ("S5", "S1"), ("S5", "S4"), ("S4", "S3"), ("S2", "S1")]:
    n_better = 0; n_sig = 0
    for sc in SCN:
        for n in [50, 100, 200, 400]:
            u = a[(a.S == x) & (a.scenario == sc) & (a.num_devices == n)].sort_values("seed").energy_joules.values
            v = a[(a.S == y) & (a.scenario == sc) & (a.num_devices == n)].sort_values("seed").energy_joules.values
            d = u - v
            if d.mean() < 0: n_better += 1
            if np.allclose(d, 0): continue
            p = stats.ttest_rel(u, v).pvalue
            if p < 0.05 / 12 and d.mean() < 0: n_sig += 1
    pair[f"{x}_vs_{y}"] = {"cells_lower_energy": n_better, "cells_lower_and_bonferroni_p<0.05": n_sig}
N["energy_pairs_12_cells"] = pair

# ---- H5 table (given) ----
h5 = pd.read_csv(f"{S}/analysis_v9/H5_table.csv"); h5.round(3).to_csv(f"{OUT}/H5_table.csv", index=False)
N["H5_mean_pct"] = round(float(h5["pct_change"].mean()), 1); N["H5_min_pct"] = round(float(h5["pct_change"].min()), 1); N["H5_max_pct"] = round(float(h5["pct_change"].max()), 3)
N["H5_by_scale_mean"] = {int(k): round(float(v), 1) for k, v in h5.groupby("num_devices")["pct_change"].mean().items()}

# ---- H1: flow-level vs uniform-70 (H1_table: a=uniform70, b=flow) ----
c = pd.read_csv(f"{S}/comparator_results_v9.csv")
hh = pd.read_csv(f"{S}/analysis_v9/H1_table.csv"); hh.to_csv(f"{OUT}/H1_table.csv", index=False)
N["H1_metrics"] = sorted(hh.metric.unique().tolist())
bb = hh[hh.metric == "benign_block_rate"]
N["H1_benign_block_by_scenario"] = {sc: {"uniform70": float(g.mean_a.mean()), "flow": float(g.mean_b.mean())} for sc, g in bb.groupby("scenario")}
dd = bb[bb.scenario == "ddos"]
N["H1_ddos_flow_block_max"] = float(dd.mean_b.max()); N["H1_ddos_uniform_block_range"] = [float(dd.mean_a.min()), float(dd.mean_a.max())]
oth = bb[bb.scenario != "ddos"]
N["H1_other_cells_flow_blocks_more_than_uniform"] = int(((oth.p_t_holm < 0.05) & (oth.mean_diff_b_minus_a > 0)).sum()); N["H1_other_cells_n"] = int(len(oth))
for m in hh.metric.unique():
    g = hh[hh.metric == m]; N[f"H1_{m}_cells_flow_lower_sig"] = int(((g.p_t_holm < 0.05) & (g.mean_diff_b_minus_a < 0)).sum()); N[f"H1_{m}_cells"] = int(len(g))
c["mode"] = c.block_mode
N["comparator_block_modes"] = sorted(c.block_mode.unique().tolist()); N["comparator_rows"] = int(len(c))

# ---- detector (flow-level, in-loop) ----
det = pd.read_csv(f"{S}/analysis_v9/detector_flow_table.csv"); det.to_csv(f"{OUT}/detector_flow_table.csv", index=False)
tot = det[["TP", "FP", "FN", "TN"]].sum()
N["detector_inloop"] = {"recall": float(tot.TP / (tot.TP + tot.FN)), "fpr": float(tot.FP / (tot.FP + tot.TN)), "precision": float(tot.TP / (tot.TP + tot.FP)),
                        "n_flows": int(tot.sum())}

# ---- tau / evasion ----
ts = pd.read_csv(f"{S}/analysis_v9/tau_summary.csv"); ts.to_csv(f"{OUT}/tau_summary.csv", index=False)
N["evasion_attack_pass_pct_tau0.5_ddos"] = {str(r): round(100 * float(ts[(ts.evasion_rho == r) & (ts.flow_tau == 0.5) & (ts.scenario == "ddos")].attack_pass_rate.iloc[0]), 2) for r in sorted(ts.evasion_rho.unique())}
N["evasion_benign_block_tau0.5_ddos"] = {str(r): float(ts[(ts.evasion_rho == r) & (ts.flow_tau == 0.5) & (ts.scenario == "ddos")].benign_block_rate.iloc[0]) for r in sorted(ts.evasion_rho.unique())}
N["tau_values"] = sorted(ts.flow_tau.unique().tolist()); N["rho_values"] = sorted(ts.evasion_rho.unique().tolist())
N["tau_ddos_rho0_attackpass"] = {str(t): round(100 * float(ts[(ts.evasion_rho == 0) & (ts.flow_tau == t) & (ts.scenario == "ddos")].attack_pass_rate.iloc[0]), 3) for t in sorted(ts.flow_tau.unique())}

# ---- wake sweep (S4..S7 at wake 7.5, 15 J) vs main sweep (wake 0) same cells ----
w = pd.read_csv(f"{S}/wake_sensitivity_v9.csv"); w["S"] = w.system.map(lambda x: SN[x])
main_same = a[a.S.isin(w.S.unique()) & a.seed.isin(w.seed.unique())].groupby("S").energy_joules.mean()
wk = w.groupby(["S", "wake_energy_j"]).energy_joules.mean().unstack()
s1_same = a[a.seed.isin(w.seed.unique()) & (a.S == "S1")].energy_joules.mean()
N["wake"] = {"seeds_in_wake": sorted(int(x) for x in w.seed.unique()), "S1_energy_same_seeds": round(float(s1_same), 0),
             "energy": {s: {"0": round(float(main_same[s]), 0), "7.5": round(float(wk.loc[s, 7.5]), 0), "15": round(float(wk.loc[s, 15.0]), 0)} for s in wk.index},
             "saving_vs_S1_pct": {s: {"0": round(100 * (main_same[s] / s1_same - 1), 1), "7.5": round(100 * (wk.loc[s, 7.5] / s1_same - 1), 1),
                                      "15": round(100 * (wk.loc[s, 15.0] / s1_same - 1), 1)} for s in wk.index}}
wn = w.groupby(["S", "wake_energy_j"]).n_wake_events.mean().unstack()
N["wake"]["mean_wake_events_per_run"] = {s: round(float(wn.loc[s, 7.5]), 1) for s in wn.index}
wk.round(1).to_csv(f"{OUT}/wake_energy.csv")

# ---- power-config rank stability ----
er = json.load(open(f"{S}/energy_rank_stability_v9.json")); N["energy_rank"] = er["rank_pivot"]["BASELINE"]; N["energy_rank_spearman_min"] = min(v["spearman_rho"] for v in er["spearman_correlations"].values())
es = pd.read_csv(f"{S}/energy_sensitivity_v9.csv"); es.to_csv(f"{OUT}/energy_sensitivity.csv", index=False)

# ---- closed form ----
bc = pd.read_csv(f"{S}/bound_check_v9.csv"); N["bound"] = {r.label: {"n": int(r.n_samples), "match": float(r.match_rate), "mismatch": int(r.n_mismatches)} for r in bc.itertuples()}
N["bound_first_mismatch_refined"] = str(bc.iloc[1].first_mismatch)
H4 = pd.read_csv(f"{S}/analysis_v9/H4_table.csv"); H4.to_csv(f"{OUT}/H4_table.csv", index=False)

# ---- standalone models ----
xs = pd.read_csv(f"{S}/standalone_xgboost_v9.csv"); xs.to_csv(f"{OUT}/standalone_xgboost.csv", index=False)
dq = pd.read_csv(f"{S}/standalone_ppo_decision_quality_v9.csv"); dq.to_csv(f"{OUT}/ppo_decision_quality.csv", index=False)
pt = pd.read_csv(f"{S}/ppo_threat_use_v9.csv").iloc[0].to_dict(); N["ppo_threat_use"] = {k: float(v) for k, v in pt.items()}
hl = pd.read_csv(f"{S}/standalone_lstm_highload_v9.csv"); hl.to_csv(f"{OUT}/lstm_highload.csv", index=False)
imp = pd.read_csv(f"{S}/standalone_xgboost_importance_v9.csv"); imp.columns = ["feature", "importance"]; N["xgb_top5_importance"] = imp.head(5).round(3).values.tolist()
fs = pd.read_csv(f"{S}/forecast_summary_v9.csv"); fs.to_csv(f"{OUT}/forecast_summary.csv", index=False)

# ---- real arm: per-window paired MAPE (H6) ----
win = pd.read_csv(f"{S}/standalone_lstm_windows_v9.csv"); win.to_csv(f"{OUT}/h6_windows.csv", index=False)
N["h6_windows_cols"] = list(win.columns)
rw = pd.read_csv(f"{S}/real_windows_v9.csv"); rw.to_csv(f"{OUT}/real_windows.csv", index=False)
N["real_windows"] = {"n": int(len(rw)), "days": rw.day.value_counts().to_dict(), "mean_pps_range": [round(float(rw.mean_pps.min()), 1), round(float(rw.mean_pps.max()), 1)]}
r = pd.read_csv(f"{S}/real_results_v9.csv"); r["S"] = r.system.map(lambda x: SN[x])
N["real_rows"] = int(len(r)); N["real_edp_pw_mean"] = {s: round(float(r[r.S == s].edp_pw.mean()), 4) for s in sorted(r.S.unique())}
N["real_edp_pw_median"] = {s: round(float(r[r.S == s].edp_pw.median()), 4) for s in sorted(r.S.unique())}
N["real_energy_J_mean"] = {s: round(float(r[r.S == s].energy_joules.mean()), 0) for s in sorted(r.S.unique())}
t = pd.read_csv(f"{S}/temporal_results_v9.csv"); N["temporal_rows"] = int(len(t))

# ---- H3 / H3b cell counts straight from tables (Holm t) ----
for nm in ["H3", "H3b", "H3_lag0"]:
    h = pd.read_csv(f"{S}/analysis_v9/{nm}_table.csv")
    out = {}
    for cmp_, g in h.groupby("cmp"):
        out[cmp_] = {"cells": int(len(g)), "S5_lower_mean_EDP": int((g.mean_diff_b_minus_a < 0).sum()) if cmp_ == "S5 vs S7" else None,
                     "holm_t_sig_S5_better": int(((g.p_t_holm < 0.05) & (g.mean_diff_b_minus_a < 0)).sum()) if cmp_ == "S5 vs S7" else None}
    N[f"{nm}_cmp_names"] = sorted(h.cmp.unique().tolist())
    # S5 better = EDP of S5 lower. Table convention: a=S7 (or S4), b=S5 -> mean_diff_b_minus_a<0 means S5 lower.
    N[f"{nm}_S5_better_sig_holm"] = {cmp_: int(((g.p_t_holm < 0.05) & (g.mean_diff_b_minus_a < 0)).sum()) for cmp_, g in h.groupby("cmp")}
    N[f"{nm}_S5_lower_mean"] = {cmp_: int((g.mean_diff_b_minus_a < 0).sum()) for cmp_, g in h.groupby("cmp")}
    N[f"{nm}_S5_worse_sig_holm"] = {cmp_: int(((g.p_t_holm < 0.05) & (g.mean_diff_b_minus_a > 0)).sum()) for cmp_, g in h.groupby("cmp")}

# H2
h2 = pd.read_csv(f"{S}/analysis_v9/H2_table.csv")
N["H2_aware_sig_better"] = int(((h2.p_t_holm < 0.05) & (h2.mean_diff_b_minus_a > 0)).sum())   # a=aware, b=blind: b-a>0 -> aware lower EDP
N["H2_aware_sig_worse"] = int(((h2.p_t_holm < 0.05) & (h2.mean_diff_b_minus_a < 0)).sum())
N["H2_ddos_cells_aware_sig_better"] = int(((h2.scenario == "ddos") & (h2.p_t_holm < 0.05) & (h2.mean_diff_b_minus_a > 0)).sum())

# ---- agent variance ----
av = pd.read_csv(f"{S}/agent_variance_summary_v9.csv"); av.round(4).to_csv(f"{OUT}/agent_variance_summary.csv", index=False)


# ---- pooled energy saving (ratio of mean energies; the energy-weighted aggregate) ----
pm = a.groupby(["S", "scenario"]).energy_joules.mean().unstack()
N["energy_saving_pooled_by_scenario"] = {s_: {sc: round(100 * (float(pm.loc[s_, sc] / pm.loc["S1", sc]) - 1), 1) for sc in SCN} for s_ in SYS}
N["energy_saving_pooled_overall"] = {s_: round(100 * (float(a[a.S == s_].energy_joules.mean() / a[a.S == "S1"].energy_joules.mean()) - 1), 1) for s_ in SYS}
ps = a.groupby(["S", "num_devices"]).energy_joules.mean().unstack()
N["energy_saving_pooled_by_scale"] = {s_: {int(n): round(100 * (float(ps.loc[s_, n] / ps.loc["S1", n]) - 1), 1) for n in ps.columns} for s_ in SYS}
# ---- H1 attack pass (uniform70 vs flow, DDoS cells) ----
ap = hh[(hh.metric == "attack_pass_rate") & (hh.scenario == "ddos")]
N["H1_attack_pass_ddos"] = {int(r.num_devices): {"uniform70": round(float(r.mean_a), 4), "flow": round(float(r.mean_b), 4)} for r in ap.itertuples()}
# ---- H2 per-cell ----
h2["aware_minus_blind_pct"] = -100 * h2.mean_diff_b_minus_a / h2.mean_a   # negative = aware lower EDP (better)
h2.to_csv(f"{OUT}/H2_table.csv", index=False)
# ---- H6 per-window ----
wp = win.pivot(index="window_id", columns="forecaster", values="mape")
N["h6_window_mape"] = {"LSTM_gt_MA_windows": int((wp["LSTM"] > wp["moving average (10)"]).sum()) if "LSTM" in wp.columns else None, "n": int(len(wp)), "cols": list(wp.columns)}

json.dump(N, open(f"{OUT}/nums.json", "w"), indent=1, default=str)
print("wrote", OUT)
