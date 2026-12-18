


import os
import pandas as pd
import numpy as np
from scipy import stats

RESULTS_DIR = "/content/drive/MyDrive/SDN_Fog_Thesis/results"
# v7: reads the NEW results file (the v6 all_results.csv is never modified).
RESULTS_FILE = os.path.join(RESULTS_DIR, "all_results_v7.csv")

SYSTEM_ORDER = [
    "system1_round_robin",
    "system2_ml_only_xgboost",
    "system3_rl_only_ppo",
    "system4_xgboost_ppo",
    "system5_lstm_xgboost_ppo",
]

SYSTEM_LABELS = {
    "system1_round_robin": "System 1 (Round-Robin)",
    "system2_ml_only_xgboost": "System 2 (ML-only)",
    "system3_rl_only_ppo": "System 3 (RL-only)",
    "system4_xgboost_ppo": "System 4 (XGBoost+PPO)",
    "system5_lstm_xgboost_ppo": "System 5 (LSTM+XGBoost+PPO)",
}

PRIMARY_METRICS = ["energy_joules", "delay_sec", "edp"]
# v7: `delay_sec` / `edp` keep the legacy convention (mean over ALL N nodes, sleeping
# nodes counted as 0 s). `*_pw` = packet-weighted over the packets actually served,
# `*_active` = mean over active nodes only. Conclusions should hold under all three.
ALT_DELAY_METRICS = ["delay_pw_sec", "edp_pw", "delay_active_sec", "edp_active"]
SECURITY_METRICS = ["benign_goodput", "benign_block_rate", "attack_pass_rate",
                    "attack_delivered_fraction", "mean_admitted_fraction"]
ALL_METRICS = (PRIMARY_METRICS + ["mean_attack_pass_rate", "overloaded_fraction"]
               + ALT_DELAY_METRICS + ["benign_goodput", "benign_block_rate"])
SCALES = [50, 100, 200, 400]
SCENARIO_ORDER = ["normal", "critical_health", "ddos"]


def load_results(results_file: str = None) -> pd.DataFrame:
    """Load and lightly validate the full results CSV."""
    results_file = results_file or RESULTS_FILE
    if not os.path.exists(results_file):
        raise FileNotFoundError(
            f"{results_file} not found — run run_all_experiments.py to "
            f"completion first."
        )
    df = pd.read_csv(results_file)
    # keep only the main-sweep design (i.i.d. traffic, default blocking) if the
    # file also holds other configurations
    if "traffic_mode" in df.columns:
        df = df[df["traffic_mode"] == "iid"]
    if "block_fraction" in df.columns:
        det = df["system"].isin(["system2_ml_only_xgboost", "system4_xgboost_ppo",
                                 "system5_lstm_xgboost_ppo"])
        df = df[(~det) | (df["block_fraction"].round(6) == 0.7)]
    expected_rows = len(SYSTEM_ORDER) * 4 * 3 * 30  # systems x scales x scenarios x seeds
    print(f"[Layer 4] Loaded {len(df):,} rows (expected {expected_rows:,}).")
    if len(df) != expected_rows:
        print(f"[Layer 4] WARNING: row count mismatch — the sweep may be "
              f"incomplete or contain duplicates. Proceeding anyway.")
    return df


# ==============================================================================
# 1. DESCRIPTIVE STATISTICS
# ==============================================================================
def compute_descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute mean and std for every metric, grouped by system (overall,
    across all device scales/scenarios/seeds combined).

    Returns:
        DataFrame with one row per system, columns are
        {metric}_mean / {metric}_std for each metric in ALL_METRICS.
    """
    rows = []
    for system in SYSTEM_ORDER:
        sub = df[df["system"] == system]
        row = {"system": SYSTEM_LABELS[system]}
        for metric in ALL_METRICS:
            row[f"{metric}_mean"] = sub[metric].mean()
            row[f"{metric}_std"] = sub[metric].std()
        rows.append(row)
    return pd.DataFrame(rows)


def print_descriptive_table(desc_df: pd.DataFrame) -> None:
    print("\n" + "=" * 100)
    print("TABLE 1 — DESCRIPTIVE STATISTICS (mean +/- std, across all 360 runs per system)")
    print("=" * 100)
    header = f"{'System':32s}"
    for metric in ALL_METRICS:
        header += f" {metric:>22s}"
    print(header)
    print("-" * len(header))
    for _, row in desc_df.iterrows():
        line = f"{row['system']:32s}"
        for metric in ALL_METRICS:
            m, s = row[f"{metric}_mean"], row[f"{metric}_std"]
            line += f" {m:9.3f} +/- {s:8.3f}"
        print(line)


def compute_descriptive_stats_by_scenario(df: pd.DataFrame) -> pd.DataFrame:
    """Same as compute_descriptive_stats, but broken down per scenario
    too (useful for the thesis's scenario-specific results tables)."""
    rows = []
    for system in SYSTEM_ORDER:
        for scenario in sorted(df["scenario"].unique()):
            sub = df[(df["system"] == system) & (df["scenario"] == scenario)]
            row = {"system": SYSTEM_LABELS[system], "scenario": scenario}
            for metric in ALL_METRICS:
                row[f"{metric}_mean"] = sub[metric].mean()
                row[f"{metric}_std"] = sub[metric].std()
            rows.append(row)
    return pd.DataFrame(rows)


# ==============================================================================
# 2. PAIRED T-TESTS BETWEEN CONSECUTIVE SYSTEMS
# ==============================================================================
def paired_ttest_between(df: pd.DataFrame, system_a: str, system_b: str, metric: str,
                          scenario: str = None) -> dict:
    """
    Run a paired t-test AND a paired Wilcoxon signed-rank test comparing
    `metric` between system_a and system_b, pairing rows by
    (num_devices, scenario, seed) — i.e. each pair compares the two
    systems under the EXACT SAME traffic realization. Optionally
    restrict to a single scenario.

    WHY BOTH TESTS: the paired t-test assumes the underlying difference
    is approximately normally distributed. delay_sec (and metrics
    derived from it, like edp) is NOT well-behaved in that sense —
    the fixed DELAY_PENALTY_SEC=1.0 overload penalty makes delay_sec
    effectively bimodal (either near-zero, or near the penalty value),
    which is why its std (0.155) exceeds its own mean (0.047) in the
    descriptive statistics. A t-test's normality assumption is
    questionable for a variable shaped like this. The Wilcoxon
    signed-rank test is the standard non-parametric alternative for
    paired samples — it makes no distributional assumption, working
    instead on the RANKS of the paired differences, so reporting it
    alongside the t-test lets a reader judge whether the significance
    conclusion is an artifact of the parametric assumption or a robust
    finding that holds either way.

    Also computes Cohen's d (effect size for paired samples): with
    n=360 pairs, even a practically trivial difference will often be
    statistically significant (p < 0.05) — Cohen's d separates
    "statistically detectable" from "practically meaningful", using
    the standard convention (|d| ~0.2 small, ~0.5 medium, ~0.8 large).

    Returns:
        dict with n_pairs, mean_a, mean_b, std_a, mean_diff,
        percent_change, t_statistic, p_value_ttest, wilcoxon_statistic,
        p_value_wilcoxon, cohens_d.
    """
    key_cols = ["num_devices", "scenario", "seed"]
    sub = df if scenario is None else df[df["scenario"] == scenario]
    a = sub[sub["system"] == system_a][key_cols + [metric]].rename(columns={metric: "a"})
    b = sub[sub["system"] == system_b][key_cols + [metric]].rename(columns={metric: "b"})
    merged = a.merge(b, on=key_cols, how="inner")

    if len(merged) == 0:
        raise ValueError(f"No matching pairs found between {system_a} and {system_b} "
                          f"on {key_cols} — check the results file for missing runs.")

    t_stat, p_val_t = stats.ttest_rel(merged["a"], merged["b"])

    diffs = merged["a"] - merged["b"]
    if (diffs == 0).all():
        # Wilcoxon is undefined (and unnecessary) when every paired
        # difference is exactly zero (identical systems on this metric).
        wilcoxon_stat, p_val_wilcoxon = float("nan"), float("nan")
    else:
        wilcoxon_stat, p_val_wilcoxon = stats.wilcoxon(merged["a"], merged["b"])

    # Cohen's d for paired samples: mean difference divided by the
    # standard deviation of the DIFFERENCES themselves (not of either
    # raw sample) — the standard formulation for paired-design effect size.
    diff_std = diffs.std()
    cohens_d = (diffs.mean() / diff_std) if diff_std != 0 else float("nan")

    mean_a, mean_b = merged["a"].mean(), merged["b"].mean()
    std_a = merged["a"].std()
    percent_change = ((mean_b - mean_a) / mean_a * 100) if mean_a != 0 else float("nan")

    # ROBUSTNESS FLAG: automatically compare the t-test's and Wilcoxon's
    # significance conclusions (both at alpha=0.05). When they AGREE
    # (both significant, or both non-significant), the finding is
    # "Robust" — not an artifact of the t-test's normality assumption.
    # When they DISAGREE, flag "Caution" — this happened for
    # System 2 vs 3's energy_joules comparison (t p=1.28e-04 significant,
    # Wilcoxon p=0.449 not significant), and should be documented with
    # explicit caution in the thesis rather than presented as a strong
    # finding. This makes the distinction automatic and visible in every
    # run, instead of requiring a manual line-by-line comparison.
    t_significant = p_val_t < 0.05
    wilcoxon_significant = (not np.isnan(p_val_wilcoxon)) and (p_val_wilcoxon < 0.05)
    if np.isnan(p_val_wilcoxon):
        robustness = "N/A (d=0)"
    elif t_significant == wilcoxon_significant:
        robustness = "Robust"
    else:
        robustness = "CAUTION"

    return {
        "n_pairs": len(merged),
        "mean_a": mean_a,
        "std_a": std_a,
        "mean_b": mean_b,
        "mean_diff": mean_b - mean_a,
        "percent_change": percent_change,
        "t_statistic": t_stat,
        "p_value": p_val_t,
        "wilcoxon_statistic": wilcoxon_stat,
        "p_value_wilcoxon": p_val_wilcoxon,
        "cohens_d": cohens_d,
        "robustness": robustness,
    }


def run_all_paired_ttests(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run paired t-tests for every CONSECUTIVE system pair
    (1v2, 2v3, 3v4, 4v5) across all three primary metrics.

    Returns:
        DataFrame with one row per (comparison, metric).
    """
    rows = []
    for i in range(len(SYSTEM_ORDER) - 1):
        system_a, system_b = SYSTEM_ORDER[i], SYSTEM_ORDER[i + 1]
        comparison_label = f"{SYSTEM_LABELS[system_a]} vs {SYSTEM_LABELS[system_b]}"
        for metric in PRIMARY_METRICS:
            result = paired_ttest_between(df, system_a, system_b, metric)
            rows.append({
                "comparison": comparison_label,
                "metric": metric,
                **result,
            })
    return pd.DataFrame(rows)


def print_ttest_table(ttest_df: pd.DataFrame) -> None:
    print("\n" + "=" * 155)
    print("TABLE 2 — PAIRED T-TEST + WILCOXON + EFFECT SIZE + ROBUSTNESS FLAG (n=360 pairs each)")
    print("=" * 155)
    header = (f"{'Comparison':45s} {'Metric':15s} {'Mean A':>10s} {'Mean B':>10s} "
              f"{'Abs Diff':>10s} {'% change':>12s} {'t p-val':>10s} {'Wilcoxon p':>11s} "
              f"{'Cohen d':>9s} {'Robustness':>11s}")
    print(header)
    print("-" * len(header))
    for _, row in ttest_df.iterrows():
        sig = "***" if row["p_value"] < 0.001 else ("**" if row["p_value"] < 0.01 else
              ("*" if row["p_value"] < 0.05 else "ns"))

        # NOTE: percent change is statistically unreliable/misleading in
        # TWO cases: (1) the baseline (mean_a) is near zero, or (2) the
        # baseline metric is heavily right-skewed (its own std exceeds
        # its mean — coefficient of variation > 1), meaning the "mean"
        # itself is dominated by a small number of extreme outlier runs
        # rather than representing typical behavior. EDP is a textbook
        # case of (2): aggregated across all three scenarios, its mean
        # is pulled up by rare severe-overload events during DDoS,
        # producing a combined mean (~3062) that doesn't represent
        # normal/critical_health traffic (EDP ~2-7) OR ddos traffic
        # (EDP ~9178) well — any percent change computed on it is
        # therefore unreliable. See the EDP-by-scenario table below for
        # the statistically sound version of this comparison.
        near_zero_baseline = abs(row["mean_a"]) < 0.01
        high_variance_baseline = (row.get("std_a", 0) > abs(row["mean_a"])) if row["mean_a"] != 0 else False
        unreliable_pct = near_zero_baseline or high_variance_baseline

        pct_display = (f"{row['percent_change']:9.1f}%" if not unreliable_pct
                        else "  N/A (unrel.)")

        wilcoxon_p_display = (f"{row['p_value_wilcoxon']:11.2e}"
                               if not np.isnan(row["p_value_wilcoxon"]) else "  n/a (d=0)")
        cohens_d_display = (f"{row['cohens_d']:9.3f}"
                             if not np.isnan(row["cohens_d"]) else "      n/a")

        robustness_marker = " <-- CHECK" if row["robustness"] == "CAUTION" else ""

        print(f"{row['comparison']:45s} {row['metric']:15s} "
              f"{row['mean_a']:10.4f} {row['mean_b']:10.4f} "
              f"{row['mean_diff']:10.4f} {pct_display:>12s} "
              f"{row['p_value']:10.2e} {wilcoxon_p_display} {cohens_d_display} "
              f"{row['robustness']:>11s}{robustness_marker}")

    n_caution = (ttest_df["robustness"] == "CAUTION").sum()
    print("\nSignificance codes (t-test): *** p<0.001, ** p<0.01, * p<0.05, ns = not significant")
    print("NOTE: '% change' is reported as N/A (unreliable) when the baseline is "
          "near zero OR heavily right-skewed (std_a > mean_a), since relative "
          "percentages become statistically meaningless in either case. Use the "
          "'Abs Diff' column, or the EDP-by-scenario table (Table 3), for a "
          "statistically sound comparison in these rows.")
    print("NOTE: the Wilcoxon signed-rank test (non-parametric, makes no "
          "normality assumption) is reported alongside the t-test since delay_sec "
          "and edp are heavily non-normal (bimodal, due to the fixed "
          "DELAY_PENALTY_SEC=1.0 overload penalty) — agreement between both "
          "tests' significance conclusions indicates the finding is robust to "
          "the t-test's distributional assumption, not an artifact of it.")
    print("NOTE: Cohen's d (paired-samples effect size) separates statistical "
          "significance from practical magnitude — with n=360 pairs, even small "
          "differences reach p<0.05, so |d| should be consulted alongside p-value "
          "(conventional benchmarks: |d|~0.2 small, ~0.5 medium, ~0.8 large).")
    print(f"\nNOTE: 'Robustness' = 'Robust' when the t-test and Wilcoxon test AGREE "
          f"on significance at alpha=0.05 (both significant or both not); "
          f"'CAUTION' when they DISAGREE, meaning the t-test's conclusion may be "
          f"an artifact of its normality assumption rather than a reliable finding. "
          f"{n_caution} of {len(ttest_df)} comparisons are flagged CAUTION in this "
          f"run — these should be documented with explicit caveats in the thesis "
          f"rather than presented as strong evidence.")
    if n_caution > 0:
        print("\nFlagged comparisons requiring explicit caution in the thesis text:")
        for _, row in ttest_df[ttest_df["robustness"] == "CAUTION"].iterrows():
            print(f"  - {row['comparison']} | {row['metric']} "
                  f"(t p={row['p_value']:.2e}, Wilcoxon p={row['p_value_wilcoxon']:.2e})")


# ==============================================================================
# 3. EDP BY SCENARIO (the statistically sound alternative to aggregate EDP)
# ==============================================================================
def print_edp_by_scenario_table(df: pd.DataFrame) -> None:
    """
    EDP aggregated across all three scenarios is heavily right-skewed
    (dominated by rare severe-overload events during DDoS), making its
    combined mean and any percent-change computed on it unreliable
    (see NOTE in print_ttest_table). This table instead reports EDP
    per scenario, which is the statistically meaningful version of the
    comparison — and also tells a MUCH clearer story: the
    security-aware systems' benefit is concentrated almost entirely in
    the DDoS scenario, where overload is actually a risk.
    """
    print("\n" + "=" * 90)
    print("TABLE 3 — ENERGY-DELAY PRODUCT (EDP) BY SCENARIO (mean, statistically sound)")
    print("=" * 90)
    header = f"{'System':30s} {'normal':>12s} {'critical_health':>17s} {'ddos':>14s}"
    print(header)
    print("-" * len(header))
    for system in SYSTEM_ORDER:
        vals = []
        for scenario in ["normal", "critical_health", "ddos"]:
            sub = df[(df["system"] == system) & (df["scenario"] == scenario)]
            vals.append(sub["edp"].mean())
        print(f"{SYSTEM_LABELS[system]:30s} {vals[0]:12.3f} {vals[1]:17.3f} {vals[2]:14.3f}")

    print("\nInterpretation: security-aware systems (2, 4, 5) show EDP nearly "
          "identical to baseline under 'normal' traffic (no threat present, so "
          "no behavioral difference expected), a modest improvement under "
          "'critical_health', and a dramatic reduction under 'ddos' — the "
          "primary scenario the security layer is designed to address.")



# ==============================================================================
# v7 ADDITIONS
# ==============================================================================
def holm_adjust(pvals) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values (family-wise error control)."""
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pp = p[ok]
    m = len(pp)
    order = np.argsort(pp)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pp[idx])
        adj[idx] = min(1.0, running)
    out[ok] = adj
    return out


def paired_by_cell(df: pd.DataFrame, metric: str, pairs=None) -> pd.DataFrame:
    """
    Paired comparison PER (scale x scenario) cell instead of pooling all 360
    pairs. Pooling hides that the effect lives in one or two cells and inflates
    significance (n=360 pairs from only 12 distinct conditions). Reports, per
    cell: mean difference (b - a) with a 95% CI, Cohen's dz, t and Wilcoxon
    p-values, and the NUMBER OF NON-ZERO PAIRS (if only a handful of pairs
    differ at all, the test is not informative). Holm-adjusted p across the
    whole table.
    """
    if pairs is None:
        pairs = [(SYSTEM_ORDER[i], SYSTEM_ORDER[i + 1]) for i in range(len(SYSTEM_ORDER) - 1)]
        pairs += [("system1_round_robin", "system5_lstm_xgboost_ppo"),
                  ("system2_ml_only_xgboost", "system4_xgboost_ppo")]
    rows = []
    for a_sys, b_sys in pairs:
        for scale in sorted(df["num_devices"].unique()):
            for scen in [s for s in SCENARIO_ORDER if s in set(df["scenario"])]:
                sub = df[(df["num_devices"] == scale) & (df["scenario"] == scen)]
                a = sub[sub["system"] == a_sys].set_index("seed")[metric]
                b = sub[sub["system"] == b_sys].set_index("seed")[metric]
                idx = a.index.intersection(b.index)
                if len(idx) < 3:
                    continue
                d = (b.loc[idx] - a.loc[idx]).astype(float)
                n = len(d)
                nz = int((d.abs() > 1e-12).sum())
                sd = d.std(ddof=1)
                if sd > 0:
                    t, p_t = stats.ttest_rel(b.loc[idx], a.loc[idx])
                    half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
                    dz = d.mean() / sd
                else:
                    t, p_t, half, dz = np.nan, np.nan, 0.0, np.nan
                if nz >= 6:
                    try:
                        p_w = stats.wilcoxon(b.loc[idx], a.loc[idx]).pvalue
                    except ValueError:
                        p_w = np.nan
                else:
                    p_w = np.nan
                rows.append({
                    "metric": metric, "a": a_sys, "b": b_sys, "num_devices": scale,
                    "scenario": scen, "n_pairs": n, "n_nonzero_pairs": nz,
                    "mean_a": float(a.loc[idx].mean()), "mean_b": float(b.loc[idx].mean()),
                    "mean_diff_b_minus_a": float(d.mean()),
                    "ci95_low": float(d.mean() - half), "ci95_high": float(d.mean() + half),
                    "cohens_dz": float(dz) if dz == dz else np.nan,
                    "p_t": float(p_t) if p_t == p_t else np.nan,
                    "p_wilcoxon": float(p_w) if p_w == p_w else np.nan,
                })
    out = pd.DataFrame(rows)
    if len(out):
        out["p_t_holm"] = holm_adjust(out["p_t"].values)
        out["p_wilcoxon_holm"] = holm_adjust(out["p_wilcoxon"].values)
    return out


def detector_table(df: pd.DataFrame) -> pd.DataFrame:
    """Interval-level confusion matrix of the XGBoost detector (flag = score > 0.5;
    positive = DDoS interval) per (system, scale, scenario), then precision / recall /
    FPR / accuracy pooled per scale. Systems 2/4/5 share the same scorer and traffic, so
    their rows should be identical — a consistency check."""
    det = df[df["system"].isin(["system2_ml_only_xgboost", "system4_xgboost_ppo",
                                "system5_lstm_xgboost_ppo"])].copy()
    if det.empty or "tp" not in det.columns:
        return pd.DataFrame()
    g = det.groupby(["system", "num_devices", "scenario"])[["tp", "fp", "fn", "tn"]].sum().reset_index()
    g["n_intervals"] = g[["tp", "fp", "fn", "tn"]].sum(axis=1)
    g["flag_rate"] = (g["tp"] + g["fp"]) / g["n_intervals"]
    return g


def detector_summary_by_scale(df: pd.DataFrame, system: str = "system4_xgboost_ppo") -> pd.DataFrame:
    det = df[df["system"] == system]
    rows = []
    for scale in sorted(det["num_devices"].unique()):
        s = det[det["num_devices"] == scale]
        tp, fp, fn, tn = (int(s[c].sum()) for c in ("tp", "fp", "fn", "tn"))
        prec = tp / (tp + fp) if tp + fp else np.nan
        rec = tp / (tp + fn) if tp + fn else np.nan
        fpr = fp / (fp + tn) if fp + tn else np.nan
        acc = (tp + tn) / (tp + fp + fn + tn)
        f1 = 2 * prec * rec / (prec + rec) if (prec == prec and rec == rec and prec + rec > 0) else np.nan
        fp_crit = int(s[s["scenario"] == "critical_health"]["fp"].sum())
        n_crit = int(s[s["scenario"] == "critical_health"][["fp", "tn"]].sum().sum())
        rows.append({"num_devices": scale, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                     "precision": prec, "recall": rec, "FPR": fpr, "accuracy": acc, "F1": f1,
                     "FPR_on_critical_health": (fp_crit / n_crit) if n_crit else np.nan})
    return pd.DataFrame(rows)


def security_availability_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per (system, scenario): benign goodput, benign traffic dropped by the filter,
    attack pass rate (attack packets admitted by the filter), overloaded fraction."""
    cols = [c for c in ["benign_goodput", "benign_block_rate", "attack_pass_rate",
                        "attack_delivered_fraction", "mean_admitted_fraction",
                        "overloaded_fraction"] if c in df.columns]
    g = df.groupby(["system", "scenario"])[cols].mean().reset_index()
    g["system"] = g["system"].map(SYSTEM_LABELS)
    return g


def delay_convention_table(df: pd.DataFrame) -> pd.DataFrame:
    """EDP per scenario under the three delay conventions (legacy / packet-weighted /
    active-nodes-only) and each system's change vs System 1. If the sign or the size
    of the S5-vs-S1 gain depends on the convention, the headline is a modelling artefact."""
    rows = []
    for scen in [s for s in SCENARIO_ORDER if s in set(df["scenario"])]:
        sub = df[df["scenario"] == scen]
        base = sub[sub["system"] == "system1_round_robin"]
        for system in SYSTEM_ORDER:
            cur = sub[sub["system"] == system]
            row = {"scenario": scen, "system": SYSTEM_LABELS[system]}
            for m in ["edp", "edp_pw", "edp_active"]:
                if m in df.columns:
                    row[m] = cur[m].mean()
                    b = base[m].mean()
                    row[m + "_vs_S1_%"] = (cur[m].mean() - b) / b * 100 if b else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def print_v7_tables(df: pd.DataFrame) -> dict:
    out = {}
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

    print("\n" + "=" * 110)
    print("TABLE 4 — DELAY-CONVENTION ROBUSTNESS (EDP per scenario; % change vs System 1)")
    print("=" * 110)
    print("legacy `edp` = delay averaged over ALL 5 nodes, sleeping nodes counted as 0 s (favours consolidation).")
    print("edp_pw = packet-weighted delay of served packets; edp_active = mean delay of ACTIVE nodes only.")
    out["delay_convention"] = delay_convention_table(df)
    print(out["delay_convention"].to_string(index=False))

    print("\n" + "=" * 110)
    print("TABLE 5 — SECURITY / AVAILABILITY (means over all scales x seeds)")
    print("=" * 110)
    print("attack_pass_rate = share of ATTACK packets admitted by the filter; benign_block_rate = share of "
          "BENIGN packets the filter drops;\nmean_admitted_fraction = share of ALL traffic admitted "
          "(this is the number v6 called 'attack pass rate').")
    out["security"] = security_availability_table(df)
    print(out["security"].to_string(index=False))

    if "tp" in df.columns and df["tp"].notna().any():
        print("\n" + "=" * 110)
        print("TABLE 6 — DETECTOR (XGBoost, flag = score > 0.5; positive = DDoS interval), per scale")
        print("=" * 110)
        out["detector"] = detector_summary_by_scale(df)
        print(out["detector"].to_string(index=False))
        dt = detector_table(df)
        piv = dt.pivot_table(index=["num_devices", "scenario"], columns="system", values="flag_rate")
        print("\nFlag rate per (scale, scenario) for Systems 2/4/5 (identical columns = same detector, same traffic):")
        print(piv.to_string())

    print("\n" + "=" * 110)
    print("TABLE 7 — PAIRED TESTS PER (scale x scenario) CELL, Holm-adjusted (family = all cells x pairs per metric)")
    print("=" * 110)
    cells = []
    for m in ["edp", "edp_pw", "energy_joules", "delay_pw_sec"]:
        if m in df.columns:
            cells.append(paired_by_cell(df, m))
    out["paired_by_cell"] = pd.concat(cells, ignore_index=True) if cells else pd.DataFrame()
    if len(out["paired_by_cell"]):
        show = out["paired_by_cell"]
        key = show[(show["a"] == "system4_xgboost_ppo") & (show["b"] == "system5_lstm_xgboost_ppo")]
        print("System 4 -> System 5 (the LSTM ablation), per cell:")
        print(key[["metric", "num_devices", "scenario", "n_nonzero_pairs", "mean_diff_b_minus_a",
                   "ci95_low", "ci95_high", "cohens_dz", "p_t_holm", "p_wilcoxon_holm"]].to_string(index=False))
        key = show[(show["a"] == "system1_round_robin") & (show["b"] == "system5_lstm_xgboost_ppo")]
        print("\nSystem 1 -> System 5 (end-to-end), per cell:")
        print(key[["metric", "num_devices", "scenario", "n_nonzero_pairs", "mean_diff_b_minus_a",
                   "ci95_low", "ci95_high", "cohens_dz", "p_t_holm", "p_wilcoxon_holm"]].to_string(index=False))
        thin = show[show["n_nonzero_pairs"] < 0.5 * show["n_pairs"]]
        print(f"\n{len(thin)} of {len(show)} cell-comparisons have fewer than half of their pairs differing "
              f"at all (n_nonzero_pairs < n_pairs/2): their p-values rest on very few pairs.")
    pd.reset_option("display.float_format")
    return out

# ==============================================================================
# ORCHESTRATION
# ==============================================================================
def run_statistical_analysis(results_file: str = None, out_suffix: str = "_v7"):
    """Full Layer-4 analysis. Outputs are written with `out_suffix` so v6 files are never
    overwritten (use out_suffix="_v7_quick" for a dry run)."""
    df = load_results(results_file)

    desc_df = compute_descriptive_stats(df)
    print_descriptive_table(desc_df)

    desc_by_scenario_df = compute_descriptive_stats_by_scenario(df)

    ttest_df = run_all_paired_ttests(df)
    print_ttest_table(ttest_df)

    print_edp_by_scenario_table(df)

    v7 = print_v7_tables(df)

    # Save everything for direct use in the thesis.
    os.makedirs(RESULTS_DIR, exist_ok=True)
    desc_df.to_csv(os.path.join(RESULTS_DIR, f"descriptive_stats{out_suffix}.csv"), index=False)
    desc_by_scenario_df.to_csv(os.path.join(RESULTS_DIR, f"descriptive_stats_by_scenario{out_suffix}.csv"), index=False)
    ttest_df.to_csv(os.path.join(RESULTS_DIR, f"paired_ttests{out_suffix}.csv"), index=False)
    for name, tbl in v7.items():
        if isinstance(tbl, pd.DataFrame) and len(tbl):
            tbl.to_csv(os.path.join(RESULTS_DIR, f"v7_{name}{out_suffix}.csv"), index=False)

    print("\n" + "=" * 70)
    print("LAYER 4 COMPLETE")
    print("=" * 70)
    print(f"Saved: {RESULTS_DIR}/descriptive_stats{out_suffix}.csv (+ by_scenario, paired_ttests, v7_*)")

    return {
        "descriptive": desc_df,
        "descriptive_by_scenario": desc_by_scenario_df,
        "ttests": ttest_df,
        "v7": v7,
    }


if __name__ == "__main__":
    results = run_statistical_analysis()

