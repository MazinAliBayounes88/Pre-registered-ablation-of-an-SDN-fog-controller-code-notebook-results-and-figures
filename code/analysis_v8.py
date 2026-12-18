"""
analysis_v8.py -- mechanical evaluation of the pre-registered hypotheses (V8_PREREG.md) and the v8 tables.

The verdicts are COMPUTED from the result files by fixed rules; nothing here is tuned after seeing results.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

from statistical_analysis import paired_by_cell, holm_adjust

SCALES = [50, 100, 200, 400]
SCEN = ["normal", "critical_health", "ddos"]
SYS_LABEL = {
    "system1_round_robin": "S1 Round-Robin", "system2_ml_only_xgboost": "S2 detector-only",
    "system3_rl_only_ppo": "S3 PPO-only", "system4_xgboost_ppo": "S4 detector+PPO",
    "system4b_xgboost_ppo_blind": "S4b detector+PPO (threat-blind)", "system5_lstm_xgboost_ppo": "S5 LSTM+detector+PPO",
    "system6_analytic_reactive": "S6 detector+analytic n*", "system7_ma_forecast_ppo": "S7 MA-forecast+detector+PPO",
}
PRIMARY = ["edp_pw", "energy_joules", "benign_goodput", "benign_block_rate", "attack_pass_rate",
           "energy_per_benign_kpkt_j", "overloaded_fraction"]
SECONDARY = ["edp", "edp_active", "delay_pw_sec", "mean_active_nodes", "edp_pw_per_goodput"]


# ------------------------------------------------------------------ loading
def load(path, sweep=None, cfg_contains=None):
    df = pd.read_csv(path)
    if sweep is not None:
        df = df[df["sweep"] == sweep]
    if cfg_contains is not None:
        df = df[df["cfg_key"].str.contains(cfg_contains, regex=False)]
    return df.reset_index(drop=True)


def completeness(df, systems, seeds, scales=SCALES, scenarios=SCEN):
    exp = len(systems) * len(scales) * len(scenarios) * len(seeds)
    return {"rows": len(df), "expected": exp, "ok": len(df) == exp}


# ------------------------------------------------------------------ descriptive tables
def descriptive(df, metrics=PRIMARY):
    g = df.groupby(["scenario", "num_devices", "system"])[[m for m in metrics if m in df.columns]]
    out = g.mean().reset_index()
    out["system"] = out["system"].map(lambda s: SYS_LABEL.get(s, s))
    return out


def by_scenario(df, metrics=PRIMARY):
    g = df.groupby(["scenario", "system"])[[m for m in metrics if m in df.columns]].mean().reset_index()
    g["system"] = g["system"].map(lambda s: SYS_LABEL.get(s, s))
    return g


def detector_flow_table(df, system="system4_xgboost_ppo"):
    """Flow-level confusion (counts of flows) per scale, pooled over scenarios, plus the FPR on critical_health."""
    d = df[df["system"] == system]
    rows = []
    for sc in sorted(d["num_devices"].unique()):
        s = d[d["num_devices"] == sc]
        tp, fp, fn, tn = (int(s[c].sum()) for c in ("tp", "fp", "fn", "tn"))
        prec = tp / (tp + fp) if tp + fp else np.nan
        rec = tp / (tp + fn) if tp + fn else np.nan
        fpr = fp / (fp + tn) if fp + tn else np.nan
        acc = (tp + tn) / max(tp + fp + fn + tn, 1)
        ch = s[s["scenario"] == "critical_health"]
        fpr_ch = ch["fp"].sum() / max(ch["fp"].sum() + ch["tn"].sum(), 1)
        rows.append({"num_devices": sc, "TP": tp, "FP": fp, "FN": fn, "TN": tn, "precision": prec,
                     "recall": rec, "FPR": fpr, "accuracy": acc, "FPR_critical_health": fpr_ch})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ paired helpers
def _cells(df, metric, a, b):
    t = paired_by_cell(df, metric, pairs=[(a, b)])
    return t


def _count(t, col="p_t_holm", alpha=0.05, sign=None):
    """number of cells with Holm p < alpha (and mean_diff sign: -1 b lower than a, +1 b higher)"""
    if t.empty:
        return 0
    m = t[col] < alpha
    if sign is not None:
        m &= np.sign(t["mean_diff_b_minus_a"]) == sign
    return int(m.sum())


# ------------------------------------------------------------------ hypotheses
def h1_selective(main_df, uniform_df, system="system4_xgboost_ppo"):
    """flow-level (main) vs uniform-70 % (comparator): benign_block_rate per cell, DDoS must satisfy <= 0.5x."""
    a = uniform_df[uniform_df["system"] == system].copy(); a["system"] = "uniform70"
    b = main_df[main_df["system"] == system].copy(); b["system"] = "flow"
    d = pd.concat([a, b], ignore_index=True)
    out = []
    for m in ("benign_block_rate", "attack_pass_rate", "benign_goodput", "edp_pw"):
        t = paired_by_cell(d, m, pairs=[("uniform70", "flow")])
        t["metric"] = m
        out.append(t)
    t = pd.concat(out, ignore_index=True)
    ddos = t[(t["metric"] == "benign_block_rate") & (t["scenario"] == "ddos")]
    ok_cells = int(((ddos["mean_b"] <= 0.5 * ddos["mean_a"]) & (ddos["p_t_holm"] < 0.05)).sum())
    verdict = "SUPPORTED" if (len(ddos) == 4 and ok_cells == 4) else "NOT SUPPORTED"
    nc = t[(t["metric"] == "benign_block_rate") & (t["scenario"] != "ddos")]
    worse = int((nc["mean_diff_b_minus_a"] > 0).sum())
    res = {"hypothesis": "H1 selective mitigation", "rule": "flow benign-block <= 0.5 x uniform-70 % in all 4 DDoS cells (Holm p<0.05)",
           "observed": f"{ok_cells}/4 DDoS cells; flow-level blocks MORE benign than uniform in {worse}/8 normal+critical cells (reported, no rule)",
           "verdict": verdict}
    return res, t


def h2_security_aware_ppo(main_df):
    t = paired_by_cell(main_df, "edp_pw", pairs=[("system4_xgboost_ppo", "system4b_xgboost_ppo_blind")])
    # mean_diff = blind - aware ; > 0 means the aware agent has the LOWER (better) EDP
    ddos = t[t["scenario"] == "ddos"]
    better = int(((ddos["mean_diff_b_minus_a"] > 0) & (ddos["p_t_holm"] < 0.05)).sum())
    other = t[t["scenario"] != "ddos"]
    worse = int(((other["mean_diff_b_minus_a"] < 0) & (other["p_t_holm"] < 0.05)).sum())
    ok = better >= 3 and worse == 0
    return {"hypothesis": "H2 security-aware PPO", "rule": "aware better in >=3/4 DDoS cells (Holm p<0.05) and not significantly worse in the 8 other cells",
            "observed": f"better in {better}/4 DDoS cells; significantly worse in {worse}/8 other cells",
            "verdict": "SUPPORTED" if ok else "NOT SUPPORTED"}, t


def h3_predictive(temporal_df, lag=1):
    """LSTM (S5) vs S7 (moving average) and vs S4 (last observed), edp_pw, temporal traffic."""
    tdf = temporal_df[temporal_df["control_lag"] == lag]
    t57 = paired_by_cell(tdf, "edp_pw", pairs=[("system7_ma_forecast_ppo", "system5_lstm_xgboost_ppo")])
    t54 = paired_by_cell(tdf, "edp_pw", pairs=[("system4_xgboost_ppo", "system5_lstm_xgboost_ppo")])
    n57 = _count(t57, sign=-1) if not t57.empty else 0
    n54 = _count(t54, sign=-1) if not t54.empty else 0
    s5 = tdf[tdf["system"] == "system5_lstm_xgboost_ppo"]
    mape_l, mape_m = s5["mape_lstm"].mean(), s5["mape_movavg"].mean()
    p_m = stats.ttest_rel(s5["mape_lstm"], s5["mape_movavg"]).pvalue if len(s5) > 2 else np.nan
    ok = (n57 >= 9) and (n54 >= 9) and (mape_l < mape_m)
    res = {"hypothesis": f"H3 predictive (control_lag={lag})",
           "rule": "S5 better than S7 and than S4 in >=9/12 cells (Holm p<0.05) AND LSTM MAPE < moving-average MAPE",
           "observed": f"S5<S7 in {n57}/12; S5<S4 in {n54}/12; MAPE LSTM {mape_l:.2f}% vs MA {mape_m:.2f}% (paired p={p_m:.3g})",
           "verdict": "SUPPORTED" if ok else "NOT SUPPORTED -> remove 'Predictive' from the title"}
    return res, pd.concat([t57.assign(cmp="S5 vs S7"), t54.assign(cmp="S5 vs S4")], ignore_index=True)


def h4_ppo_vs_closed_form(main_df, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    a = main_df[main_df["system"] == "system4_xgboost_ppo"].set_index(["num_devices", "scenario", "seed"])["edp_pw"]
    b = main_df[main_df["system"] == "system6_analytic_reactive"].set_index(["num_devices", "scenario", "seed"])["edp_pw"]
    idx = a.index.intersection(b.index)
    ratio = (a.loc[idx] / b.loc[idx]).replace([np.inf, -np.inf], np.nan).dropna()
    rows = []
    for sc in SCEN + ["ALL"]:
        r = ratio if sc == "ALL" else ratio[ratio.index.get_level_values("scenario") == sc]
        v = r.to_numpy()
        if len(v) == 0:
            continue
        boots = np.median(rng.choice(v, size=(n_boot, len(v)), replace=True), axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append({"scenario": sc, "n": len(v), "median_ratio_S4_over_S6": float(np.median(v)), "ci95_low": float(lo),
                     "ci95_high": float(hi), "within_2pct": bool(lo >= 0.98 and hi <= 1.02)})
    t = pd.DataFrame(rows)
    al = t[t["scenario"] == "ALL"].iloc[0] if len(t) else None
    if al is not None and al["within_2pct"]:
        verdict = "SUPPORTED (PPO matches the closed form)"
    elif al is not None and al["ci95_high"] < 0.98:
        verdict = "PPO BETTER than the closed form (CI below 0.98)"
    elif al is not None and al["ci95_low"] > 1.02:
        verdict = "PPO WORSE than the closed form (CI above 1.02)"
    else:
        verdict = "INCONCLUSIVE (CI not inside [0.98, 1.02] and not clearly on one side)"
    return {"hypothesis": "H4 PPO vs closed form", "rule": "median EDP ratio S4/S6 with 95 % CI inside [0.98, 1.02]",
            "observed": ("" if al is None else f"median {al['median_ratio_S4_over_S6']:.3f} CI [{al['ci95_low']:.3f}, {al['ci95_high']:.3f}]"),
            "verdict": verdict}, t


def h5_energy(main_df):
    rows = []
    for sc in SCALES:
        for scen in SCEN:
            s = main_df[(main_df["num_devices"] == sc) & (main_df["scenario"] == scen)]
            a = s[s["system"] == "system1_round_robin"].set_index("seed")["energy_per_benign_kpkt_j"]
            b = s[s["system"] == "system4_xgboost_ppo"].set_index("seed")["energy_per_benign_kpkt_j"]
            idx = a.index.intersection(b.index)
            d = (b.loc[idx] - a.loc[idx]).dropna()
            if len(d) < 3:
                continue
            half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            rows.append({"num_devices": sc, "scenario": scen, "S1_J_per_kpkt": float(a.loc[idx].mean()),
                         "S4_J_per_kpkt": float(b.loc[idx].mean()), "pct_change": float(100 * d.mean() / a.loc[idx].mean()),
                         "ci95_pct_low": float(100 * (d.mean() - half) / a.loc[idx].mean()),
                         "ci95_pct_high": float(100 * (d.mean() + half) / a.loc[idx].mean())})
    t = pd.DataFrame(rows)
    return {"hypothesis": "H5 energy per delivered benign packet", "rule": "reported, no sign assumed",
            "observed": ("mean change S4 vs S1 = %.1f %% (range %.1f .. %.1f)" % (t["pct_change"].mean(), t["pct_change"].min(), t["pct_change"].max()) if len(t) else "n/a"),
            "verdict": "REPORTED"}, t


def evaluate_hypotheses(main_df, uniform_df, temporal_df, lag0_df=None):
    out, tabs = [], {}
    for name, fn in (("H1", lambda: h1_selective(main_df, uniform_df)), ("H2", lambda: h2_security_aware_ppo(main_df)),
                     ("H3", lambda: h3_predictive(temporal_df, 1)), ("H4", lambda: h4_ppo_vs_closed_form(main_df)),
                     ("H5", lambda: h5_energy(main_df))):
        r, t = fn()
        out.append(r); tabs[name] = t
    if "control_lag" in temporal_df.columns and (temporal_df["control_lag"] == 0).any():
        r, t = h3_predictive(temporal_df, 0)
        r["hypothesis"] += " [comparator: expected NOT to help]"
        out.append(r); tabs["H3_lag0"] = t
    return pd.DataFrame(out), tabs


# ------------------------------------------------------------------ tau x rho sweep
def tau_summary(tau_df):
    g = tau_df.groupby(["evasion_rho", "flow_tau", "scenario"])[
        ["benign_block_rate", "attack_pass_rate", "benign_goodput", "edp_pw", "energy_joules"]].mean().reset_index()
    return g


def plot_tau_curve(tau_df, path=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = tau_df[tau_df["scenario"] == "ddos"].groupby(["evasion_rho", "flow_tau"])[["benign_block_rate", "attack_pass_rate"]].mean().reset_index()
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for rho, g in d.groupby("evasion_rho"):
        g = g.sort_values("flow_tau")
        ax.plot(100 * g["benign_block_rate"], 100 * g["attack_pass_rate"], marker="o", label=f"evasion rho={rho:g}")
        for _, r in g.iterrows():
            ax.annotate(f"{r['flow_tau']:g}", (100 * r["benign_block_rate"], 100 * r["attack_pass_rate"]), fontsize=7,
                        xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("benign traffic blocked (%)"); ax.set_ylabel("attack traffic passed (%)")
    ax.set_title("Flow-level mitigation trade-off (DDoS, S4); labels = threshold tau")
    ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout()
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fig.savefig(path, dpi=200)
    return fig


# ------------------------------------------------------------------ held-out checks
def heldout_transitions(pool, seeds=range(1901, 1906), traffic_mode="iid"):
    """Held-out admitted-load transitions (seeds disjoint from training and evaluation) for the offline PPO checks."""
    import train_models as tm
    series = tm.simulate_admitted_series(pool, seeds=seeds, traffic_mode=traffic_mode)
    return tm.build_transitions(series)


def ppo_threat_use(aware, blind, tr, n_nodes=5, capacity=20000.0):
    """Offline check on held-out transitions: (i) fraction of decisions that change when the threat input is zeroed,
    (ii) mean reward (-log10 EDP on the realised next load) of the aware and the blind agent."""
    from ppo_orchestrator import reward_value
    L, T, N = tr["obs_load"], tr["obs_threat"], tr["next_load"]
    idx = np.random.default_rng(0).choice(len(L), size=min(3000, len(L)), replace=False)
    chg = r_a = r_b = 0.0
    for i in idx:
        na = aware.n_active_for(L[i], T[i]); n0 = aware.n_active_for(L[i], 0.0); nb = blind.n_active_for(L[i], T[i])
        chg += (na != n0)
        r_a += reward_value(N[i], na, "v2", n_nodes, capacity)
        r_b += reward_value(N[i], nb, "v2", n_nodes, capacity)
    n = len(idx)
    flagged = float((T[idx] > 0).mean())
    return {"decisions_changed_by_threat_input": chg / n, "mean_reward_aware": r_a / n, "mean_reward_blind": r_b / n,
            "share_of_transitions_with_flags": flagged, "n_eval": n}


# ------------------------------------------------------------------ forecast benchmark on ADMITTED series
def forecast_benchmark_v8(pool, predictors: dict, traffic_modes=("iid", "temporal"), seeds=range(1901, 1906), w=10):
    import train_models as tm

    def mape(p, t):
        ok = t > 0
        return float(np.mean(np.abs(p[ok] - t[ok]) / t[ok]) * 100.0)

    rows = []
    for mode in traffic_modes:
        series = tm.simulate_admitted_series(pool, seeds=seeds, traffic_mode=mode)
        for s in series:
            eff = s["admitted"]
            T = len(eff)
            idx = np.arange(w, T - 1)
            target = eff[idx + 1]
            cums = np.cumsum(eff)
            base = {"persistence": eff[idx], "moving average (10)": np.array([eff[i - w + 1: i + 1].mean() for i in idx]),
                    "running mean": cums[idx] / (idx + 1)}
            for name, pred in base.items():
                rows.append({"traffic": mode, "scale": s["scale"], "scenario": s["scenario"], "seed": s["seed"],
                             "forecaster": name, "mape": mape(pred, target)})
            for name, lp in predictors.items():
                pred = np.array([lp.predict_next(list(eff[max(0, i - w + 1): i + 1])) for i in idx])
                rows.append({"traffic": mode, "scale": s["scale"], "scenario": s["scenario"], "seed": s["seed"],
                             "forecaster": name, "mape": mape(pred, target)})
    return pd.DataFrame(rows)


def forecast_summary_v8(df):
    return df.groupby(["traffic", "forecaster"])["mape"].mean().unstack("forecaster").round(2)


# ------------------------------------------------------------------ one-call report
def full_report(res_dir, suffix="_v8", out_dir=None):
    """Load the v8 files from res_dir, evaluate all hypotheses mechanically and write tables/figures."""
    out_dir = out_dir or os.path.join(res_dir, f"analysis{suffix}")
    os.makedirs(out_dir, exist_ok=True)
    p = lambda n: os.path.join(res_dir, f"{n}{suffix}.csv")
    main = load(p("all_results"), sweep="main")
    unif = load(p("comparator_results"), sweep="uniform70")
    temp = load(p("temporal_results"))
    hyp, tabs = evaluate_hypotheses(main, unif, temp)
    hyp.to_csv(os.path.join(out_dir, "hypotheses_verdicts.csv"), index=False)
    for k, t in tabs.items():
        t.to_csv(os.path.join(out_dir, f"{k}_table.csv"), index=False)
    descriptive(main).to_csv(os.path.join(out_dir, "descriptive_main.csv"), index=False)
    by_scenario(main).to_csv(os.path.join(out_dir, "by_scenario_main.csv"), index=False)
    detector_flow_table(main).to_csv(os.path.join(out_dir, "detector_flow_table.csv"), index=False)
    if os.path.exists(p("tau_sensitivity")):
        tau = pd.concat([pd.read_csv(p("tau_sensitivity"))], ignore_index=True)
        tau_summary(tau).to_csv(os.path.join(out_dir, "tau_summary.csv"), index=False)
        plot_tau_curve(tau, os.path.join(out_dir, "tau_tradeoff.png"))
    return hyp, tabs, {"main": main, "uniform": unif, "temporal": temp}
