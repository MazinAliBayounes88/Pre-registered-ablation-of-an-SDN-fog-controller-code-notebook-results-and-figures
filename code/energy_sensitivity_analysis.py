

import numpy as np
import pandas as pd
from scipy import stats

import energy_delay_model
from experiment_runner import run_experiment, SYSTEM_NAMES
from train_models import train_all

# --------------------------------------------------------------------------
# Power configurations to test (Watts): (P_sleep, P_idle, P_max)
# --------------------------------------------------------------------------
POWER_CONFIGS = {
    "LOW":      {"P_SLEEP_WATTS": 0.2, "P_IDLE_WATTS": 3.0, "P_MAX_WATTS": 10.0},
    "BASELINE": {"P_SLEEP_WATTS": 0.5, "P_IDLE_WATTS": 5.0, "P_MAX_WATTS": 15.0},  # thesis default
    "HIGH":     {"P_SLEEP_WATTS": 1.0, "P_IDLE_WATTS": 7.0, "P_MAX_WATTS": 20.0},
}

# Representative subset (NOT the full 1,800-run sweep — this analysis
# only needs to establish whether RANKING is stable, which a reduced
# sample answers just as well as the full sweep, at a fraction of the
# compute cost).
REPRESENTATIVE_DEVICE_SCALE = 200   # a representative mid-range scale
REPRESENTATIVE_SEEDS = list(range(1, 6))  # 5 seeds (not 30) per config
SCENARIOS = ["normal", "critical_health", "ddos"]
FIXED_PACKET_SIZE_BYTES = 512
FIXED_BANDWIDTH_MBPS = 1000


def _apply_power_config(config: dict) -> dict:
    """
    Temporarily override energy_delay_model's module-level power
    constants, returning the PREVIOUS values so they can be restored
    afterward. Since experiment_runner.py's functions read these
    constants via the shared energy_delay_model module namespace at
    call time (not via captured closures), reassigning them here
    takes effect immediately for all subsequent calls.
    """
    previous = {
        "P_SLEEP_WATTS": energy_delay_model.P_SLEEP_WATTS,
        "P_IDLE_WATTS": energy_delay_model.P_IDLE_WATTS,
        "P_MAX_WATTS": energy_delay_model.P_MAX_WATTS,
    }
    energy_delay_model.P_SLEEP_WATTS = config["P_SLEEP_WATTS"]
    energy_delay_model.P_IDLE_WATTS = config["P_IDLE_WATTS"]
    energy_delay_model.P_MAX_WATTS = config["P_MAX_WATTS"]
    return previous


def _restore_power_config(previous: dict) -> None:
    energy_delay_model.P_SLEEP_WATTS = previous["P_SLEEP_WATTS"]
    energy_delay_model.P_IDLE_WATTS = previous["P_IDLE_WATTS"]
    energy_delay_model.P_MAX_WATTS = previous["P_MAX_WATTS"]


def run_energy_sensitivity_analysis() -> pd.DataFrame:
    """
    Run the representative subset under each power configuration,
    recording mean energy_joules per system per configuration.

    Returns:
        DataFrame with columns [config, system, mean_energy_joules,
        rank] — one row per (config, system) combination.
    """
    print("=" * 70)
    print("ENERGY CALIBRATION SENSITIVITY ANALYSIS")
    print("=" * 70)
    print(f"[Sensitivity] Representative subset: {REPRESENTATIVE_DEVICE_SCALE} devices, "
          f"{len(SCENARIOS)} scenarios, {len(REPRESENTATIVE_SEEDS)} seeds per system "
          f"= {len(SYSTEM_NAMES) * len(SCENARIOS) * len(REPRESENTATIVE_SEEDS)} runs per config, "
          f"x {len(POWER_CONFIGS)} configs.")

    models = train_all(force=False)
    rows = []

    for config_name, config_values in POWER_CONFIGS.items():
        print(f"\n[Sensitivity] Running configuration: {config_name} "
              f"(P_sleep={config_values['P_SLEEP_WATTS']}W, P_idle={config_values['P_IDLE_WATTS']}W, "
              f"P_max={config_values['P_MAX_WATTS']}W)")

        previous = _apply_power_config(config_values)
        try:
            for system_name in SYSTEM_NAMES:
                energies = []
                for scenario in SCENARIOS:
                    for seed in REPRESENTATIVE_SEEDS:
                        result = run_experiment(
                            system_name=system_name,
                            models=models,
                            num_devices=REPRESENTATIVE_DEVICE_SCALE,
                            packet_size_bytes=FIXED_PACKET_SIZE_BYTES,
                            bandwidth_mbps=FIXED_BANDWIDTH_MBPS,
                            scenario=scenario,
                            seed=seed,
                        )
                        energies.append(result["energy_joules"])

                mean_energy = float(np.mean(energies))
                rows.append({
                    "config": config_name,
                    "system": system_name,
                    "mean_energy_joules": mean_energy,
                })
                print(f"  {system_name:30s} mean_energy={mean_energy:10.2f} J "
                      f"(n={len(energies)})")
        finally:
            _restore_power_config(previous)  # always restore, even on error

    df = pd.DataFrame(rows)

    # Rank systems by energy WITHIN each config (1 = lowest energy = best).
    df["rank"] = df.groupby("config")["mean_energy_joules"].rank(method="min")

    return df


def analyze_rank_stability(df: pd.DataFrame) -> dict:
    """
    Check whether each system's rank is preserved across all three
    power configurations, and compute Spearman rank correlation
    between each pair of configurations as a formal stability measure.

    Returns:
        dict with 'rank_pivot' (system x config rank table),
        'spearman_correlations' (pairwise correlations between configs),
        and 'ranking_fully_stable' (bool).
    """
    print("\n" + "=" * 70)
    print("RANK STABILITY ANALYSIS")
    print("=" * 70)

    rank_pivot = df.pivot(index="system", columns="config", values="rank")
    print("\nSystem ranking by mean energy (1 = lowest/best) under each configuration:")
    print(rank_pivot.to_string())

    configs = list(POWER_CONFIGS.keys())
    correlations = {}
    for i in range(len(configs)):
        for j in range(i + 1, len(configs)):
            c1, c2 = configs[i], configs[j]
            rho, p_val = stats.spearmanr(rank_pivot[c1], rank_pivot[c2])
            correlations[f"{c1}_vs_{c2}"] = {"spearman_rho": rho, "p_value": p_val}
            print(f"\nSpearman rank correlation ({c1} vs {c2}): "
                  f"rho={rho:.4f}, p={p_val:.4f}")

    ranking_fully_stable = (rank_pivot.nunique(axis=1) == 1).all()

    print(f"\n{'='*70}")
    if ranking_fully_stable:
        print("RESULT: System ranking by energy consumption is IDENTICAL "
              "across all three power configurations (LOW, BASELINE, HIGH).")
        print("CONCLUSION: The comparative conclusions in this thesis are "
              "robust to uncertainty in absolute power model calibration — "
              "they depend on the RELATIVE energy profile across systems "
              "(driven by node activation/sleep patterns), not the exact "
              "absolute wattage values assumed.")
    else:
        unstable_systems = rank_pivot[rank_pivot.nunique(axis=1) > 1]
        print("RESULT: Ranking was NOT fully identical across configurations. "
              "Systems with rank changes:")
        print(unstable_systems.to_string())
        print("CONCLUSION: Document this partial sensitivity explicitly rather "
              "than claiming full robustness — report which specific "
              "comparisons are/aren't affected.")
    print("=" * 70)

    return {
        "rank_pivot": rank_pivot,
        "spearman_correlations": correlations,
        "ranking_fully_stable": bool(ranking_fully_stable),
    }


if __name__ == "__main__":
    energy_df = run_energy_sensitivity_analysis()
    stability_results = analyze_rank_stability(energy_df)

    energy_df.to_csv("/content/energy_sensitivity_results.csv", index=False)
    print("\n[Sensitivity] Saved: /content/energy_sensitivity_results.csv")

