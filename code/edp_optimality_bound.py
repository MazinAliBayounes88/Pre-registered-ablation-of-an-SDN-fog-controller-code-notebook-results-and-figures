

import math
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from energy_delay_model import (calculate_utilization, calculate_power, calculate_delay,
                                 NodeState, P_SLEEP_WATTS, P_IDLE_WATTS, P_MAX_WATTS)

N_NODES = 5
CAPACITY_PPS = 20000  # must match experiment_runner.py's NODE_CAPACITY_PPS
RESULTS_DIR = "/content/drive/MyDrive/SDN_Fog_Thesis/results"
SUFFIX = ""        # "_quick" in QUICK mode (reads all_results_v7_quick.csv, writes *_v7_quick outputs)
FIGURES_DIR = f"{RESULTS_DIR}/figures_v7"


# ==============================================================================
# 1. CLOSED-FORM BOUND (REVISED, TWO-REGIME) vs BRUTE-FORCE VERIFICATION
# ==============================================================================
def edp_for_n(offered_rate: float, n_active: int, n_nodes: int = N_NODES,
              capacity: float = CAPACITY_PPS) -> float:
    """Compute EDP for a given number of active nodes under a given
    offered load, using the SAME energy/delay formulas as the rest of
    the codebase (energy_delay_model.py)."""
    per_node_rate = offered_rate / n_active
    total_energy, delays = 0.0, []
    for i in range(n_nodes):
        if i < n_active:
            util = calculate_utilization(per_node_rate, capacity)
            total_energy += calculate_power(NodeState.ACTIVE, util)
            delays.append(calculate_delay(per_node_rate, capacity))
        else:
            total_energy += calculate_power(NodeState.SLEEP, 0.0)
    mean_delay = sum(delays) / len(delays) if delays else 0.0
    return total_energy * mean_delay


def brute_force_optimal_n(offered_rate: float) -> int:
    """Ground truth: try every possible n and return the one minimizing EDP."""
    return min(range(1, N_NODES + 1), key=lambda n: edp_for_n(offered_rate, n))


def naive_closed_form_optimal_n(offered_rate: float) -> int:
    """STAGE 1 (naive, documented as a failed first attempt):
    n* = ceil(L / C), capped at N_NODES. Kept here for the thesis's
    documented comparison, NOT used as the final bound."""
    return min(N_NODES, max(1, math.ceil(offered_rate / CAPACITY_PPS)))


def refined_closed_form_optimal_n(offered_rate: float, n_nodes: int = N_NODES,
                                   capacity: float = CAPACITY_PPS) -> int:
    """
    STAGE 2 (revised, derived analytical solution — see module docstring
    for the full derivation).

    Regime A (saturation): if offered_rate > n_nodes * capacity, no n
    avoids the fixed overload delay penalty, so the energy-minimizing
    choice n*=1 is optimal.

    Regime B (feasible): solve the continuous relaxation via calculus,
    then select the best INTEGER candidate near that continuous optimum.

    CORRECTION 1 (strict stability bound): the feasible lower bound is
    floor(L/C) + 1, NOT ceil(L/C). These differ exactly when L/C is an
    integer — ceil(L/C) would then equal L/C itself, placing the system
    at utilization = 1.0 exactly, where the M/M/1 delay term is
    undefined (division by zero). floor(L/C)+1 guarantees strict
    stability (n > L/C) in all cases. In practice this rarely changes
    the result for continuously-distributed loads, but is the
    mathematically correct bound.

    CORRECTION 2 (neighbor evaluation instead of blind rounding): rather
    than naively rounding the continuous optimum n*_continuous to the
    nearest integer, this explicitly evaluates the TRUE (discrete) EDP
    at both integer neighbors (floor and ceil of n*_continuous, clamped
    to the feasible range) and selects whichever ACTUALLY minimizes
    EDP(n). Since EDP(n) is not symmetric around its continuous
    minimum, ordinary rounding can occasionally select the wrong
    integer even when a neighbor is available and cheap to check.
    """
    total_capacity = n_nodes * capacity
    if offered_rate > total_capacity:
        return 1  # Regime A: saturation — minimize energy since delay is fixed

    a = P_IDLE_WATTS - P_SLEEP_WATTS
    rho = offered_rate / capacity
    b = n_nodes * P_SLEEP_WATTS + (P_MAX_WATTS - P_IDLE_WATTS) * rho

    if a <= 0 or rho <= 0:
        n_star_continuous = max(1.0, rho)
    else:
        n_star_continuous = rho + math.sqrt(rho ** 2 + rho * b / a)

    # CORRECTION 1: strict lower bound floor(L/C) + 1, not ceil(L/C).
    n_min_feasible = max(1, math.floor(rho) + 1)

    # CORRECTION 2: evaluate the true discrete EDP at both integer
    # neighbors of the continuous optimum (clamped to the feasible
    # range), and pick whichever is actually better — instead of
    # trusting round() blindly.
    candidates = {
        int(min(n_nodes, max(n_min_feasible, math.floor(n_star_continuous)))),
        int(min(n_nodes, max(n_min_feasible, math.ceil(n_star_continuous)))),
    }
    return min(candidates, key=lambda n: edp_for_n(offered_rate, n, n_nodes, capacity))


def verify_closed_form_bound(closed_form_fn, label: str, n_samples: int = 2000,
                              seed: int = 123) -> dict:
    """
    Compare a given closed-form n*(L) function against brute-force
    search across many randomly sampled offered loads.
    """
    print("=" * 70)
    print(f"VERIFYING: {label}")
    print("=" * 70)

    rng = np.random.default_rng(seed)
    total_capacity = N_NODES * CAPACITY_PPS
    offered_rates = rng.uniform(0.01, 1.3, size=n_samples) * total_capacity

    matches = 0
    mismatches = []
    for L in offered_rates:
        n_brute = brute_force_optimal_n(L)
        n_closed = closed_form_fn(L)
        if n_brute == n_closed:
            matches += 1
        else:
            mismatches.append((L, n_brute, n_closed))

    match_rate = matches / n_samples
    print(f"'{label}' matches brute-force optimum in "
          f"{matches}/{n_samples} samples ({match_rate:.1%}).")

    if mismatches:
        print(f"\n{len(mismatches)} mismatches found. First 5:")
        for L, n_brute, n_closed in mismatches[:5]:
            print(f"  L={L:9.1f} pps  brute-force n*={n_brute}  closed-form n*={n_closed}")
    else:
        print("\nPERFECT MATCH across all sampled loads.")

    return {"label": label, "match_rate": match_rate, "n_mismatches": len(mismatches),
            "mismatches": mismatches}


# ==============================================================================
# 2. APPLY BOUND TO ACTUAL 1,800-RUN RESULTS — OPTIMALITY GAP
# ==============================================================================
def compute_optimality_gap(results_file: str = None) -> pd.DataFrame:
    """
    v7 — SAME-LOAD OPTIMALITY GAP.

    Every run in all_results_v7.csv also logs a reference policy driven on the SAME
    admitted load the system itself handled in each interval: the EDP-optimal node
    count n*(L) (brute force over n = 1..N, i.e. the objective behind Eq. 5), measured
    with the identical run-level energy/delay accounting (columns oracle_energy_joules,
    oracle_edp, oracle_edp_active). The gap is therefore actual / reference, run by run.

    v6 divided a run-level EDP (energy summed over hundreds of intervals, sleeping nodes
    counted as 0 s of delay) by a per-interval EDP, so its ratios (hundreds to thousands)
    had no meaning, and for the detector systems it also ignored that they shed traffic.

    Reading the table: the reference is a PER-INTERVAL optimum, whereas the run-level EDP is
    (sum of energy) x (mean delay), so it is a reference, not a strict lower bound: a ratio
    slightly below 1 is possible. Use the `active` convention (mean delay of the ACTIVE nodes)
    for the headline: the legacy convention averages over all N nodes with sleepers at 0 s and
    therefore favours consolidation.
    """
    results_file = results_file or f"{RESULTS_DIR}/all_results_v7{SUFFIX}.csv"
    print("\n" + "=" * 70)
    print("STEP 2: SAME-LOAD OPTIMALITY GAP — ACTUAL EDP vs EDP-OPTIMAL n*(L) ON THE SAME ADMITTED LOAD")
    print("=" * 70)
    df = pd.read_csv(results_file)
    if "oracle_edp_active" not in df.columns:
        raise RuntimeError(f"{results_file} has no oracle_* columns: re-run the v7 sweep (they are written by experiment_runner v7).")
    df["ratio_active"] = df["edp_active"] / df["oracle_edp_active"]
    df["ratio_legacy"] = df["edp"] / df["oracle_edp"]

    rows = []
    for (system, scale, scenario), sub in df.groupby(["system", "num_devices", "scenario"]):
        rows.append({
            "system": system, "num_devices": int(scale), "scenario": scenario, "n_runs": len(sub),
            "actual_edp_active": sub["edp_active"].mean(), "reference_edp_active": sub["oracle_edp_active"].mean(),
            "median_ratio_active": sub["ratio_active"].median(),
            "actual_edp_legacy": sub["edp"].mean(), "reference_edp_legacy": sub["oracle_edp"].mean(),
            "median_ratio_legacy": sub["ratio_legacy"].median(),
            "actual_energy_J": sub["energy_joules"].mean(), "reference_energy_J": sub["oracle_energy_joules"].mean(),
        })
    gap_df = pd.DataFrame(rows)
    order = ["system1_round_robin", "system2_ml_only_xgboost", "system3_rl_only_ppo",
             "system4_xgboost_ppo", "system5_lstm_xgboost_ppo"]
    gap_df["system"] = pd.Categorical(gap_df["system"], [o for o in order if o in set(gap_df["system"])], ordered=True)
    gap_df = gap_df.sort_values(["scenario", "num_devices", "system"]).reset_index(drop=True)
    gap_df["system"] = gap_df["system"].astype(str)

    pooled = (df.groupby(["scenario", "system"])[["ratio_active", "ratio_legacy"]].median().round(3))
    print("\nPer (system x scale x scenario), run-level EDP, `active` convention (median per-run ratio actual / reference):")
    print(gap_df[["system", "num_devices", "scenario", "n_runs", "actual_edp_active", "reference_edp_active",
                  "median_ratio_active", "median_ratio_legacy"]].round(4).to_string(index=False))
    print("\nMedian per-run ratio pooled over scales (1.0 = equal to the EDP-optimal n* on the same admitted load):")
    print(pooled.unstack("system").round(3).to_string())
    return gap_df


def plot_optimality_gap(gap_df: pd.DataFrame):
    """Grouped bars: median per-run ratio (actual EDP / EDP of the n*(L) reference on the same
    admitted load), per scenario and system, `active` delay convention. 1.0 = the reference."""
    scenarios = ["normal", "critical_health", "ddos"]
    systems = [s for s in ["system1_round_robin", "system2_ml_only_xgboost", "system3_rl_only_ppo",
                           "system4_xgboost_ppo", "system5_lstm_xgboost_ppo"] if s in set(gap_df["system"])]
    colors = ["#94a3b8", "#60a5fa", "#818cf8", "#34d399", "#f59e0b"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    for ax, scenario in zip(axes, scenarios):
        sub = gap_df[gap_df["scenario"] == scenario]
        vals = [float(sub[sub["system"] == s]["median_ratio_active"].median()) for s in systems]
        bars = ax.bar(range(len(systems)), vals, color=colors[:len(systems)], edgecolor="black")
        ax.axhline(1.0, color="black", lw=1, ls="--")
        ax.set_yscale("log")
        ax.set_xticks(range(len(systems)))
        ax.set_xticklabels([s.split("_")[0].replace("system", "S") for s in systems])
        ax.set_title(scenario.replace("_", " ").title())
        ax.grid(axis="y", alpha=0.3)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v * 1.08, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    axes[0].set_ylabel("actual EDP / EDP of n*(L) on the same admitted load (log)")
    fig.suptitle("Fig. — Same-load optimality gap (median over scales and seeds; 1.0 = EDP-optimal node count)", y=1.02)
    fig.tight_layout()
    out_dir = f"{FIGURES_DIR}{SUFFIX}"
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(f"{out_dir}/fig_edp_optimality_gap.png", dpi=200, bbox_inches="tight")
    print(f"\n[Saved] {out_dir}/fig_edp_optimality_gap.png")
    plt.close(fig)


if __name__ == "__main__":
    print("STAGE 1: Naive heuristic (documented as a failed first attempt)")
    naive_result = verify_closed_form_bound(naive_closed_form_optimal_n,
                                             "Naive: n*=ceil(L/C)")

    print("\n\nSTAGE 2: Refined analytical solution (the actual contribution)")
    refined_result = verify_closed_form_bound(refined_closed_form_optimal_n,
                                               "Refined: two-regime calculus-derived n*(L)")

    print("\n" + "=" * 70)
    print("STAGE 1 vs STAGE 2 COMPARISON")
    print("=" * 70)
    print(f"Naive heuristic match rate:   {naive_result['match_rate']:.1%}")
    print(f"Refined solution match rate:  {refined_result['match_rate']:.1%}")

    gap_df = compute_optimality_gap()
    plot_optimality_gap(gap_df)
    gap_df.to_csv(f"{RESULTS_DIR}/edp_optimality_gap_v7.csv", index=False)
    print(f"\n[Saved] {RESULTS_DIR}/edp_optimality_gap_v7.csv")














































































































