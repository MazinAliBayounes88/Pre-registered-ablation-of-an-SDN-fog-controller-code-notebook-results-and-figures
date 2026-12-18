import os
import csv
import json
import time

import experiment_runner as er
from experiment_runner import (
    run_experiment, SYSTEM_NAMES, ALL_SYSTEM_NAMES, NUM_INTERVALS_PER_RUN, RESULT_EXTRA_FIELDS, DETECTOR_SYSTEMS,
)
from train_models import train_all, models_for

# ==============================================================================
# v8/v9: generic, resumable sweeps. Every row carries `sweep` (which experiment) and `cfg_key` (the exact set of
# run-time overrides), so different experiments can share one CSV without ever being confused or double counted.
# ==============================================================================
RESULTS_DIR = "/content/drive/MyDrive/SDN_Fog_Thesis/results"
SUFFIX = "_v9"

DEVICE_SCALES = [50, 100, 200, 400]
SCENARIOS = ["normal", "critical_health", "ddos"]
FIXED_PACKET_SIZE_BYTES = 512
FIXED_BANDWIDTH_MBPS = 1000

# evaluation seeds are disjoint from every training seed (>= 20,000) and from the debugging seeds (1-3)
MAIN_SEEDS = list(range(1001, 1031))       # 30 paired traffic seeds
SMALL_SEEDS = list(range(1001, 1011))      # 10 seeds for the sensitivity sweeps

CSV_FIELDNAMES = [
    "system", "num_devices", "packet_size_bytes", "bandwidth_mbps",
    "scenario", "seed", "energy_joules", "delay_sec", "edp",
    "mean_attack_pass_rate", "overloaded_fraction",
] + RESULT_EXTRA_FIELDS + ["sweep", "cfg_key"]


def results_path(name: str, suffix: str = None) -> str:
    return os.path.join(RESULTS_DIR, f"{name}{SUFFIX if suffix is None else suffix}.csv")


def make_cfg_key(cfg: dict, traffic_mode: str) -> str:
    return json.dumps({"traffic": traffic_mode, **{k: cfg[k] for k in sorted(cfg)}}, sort_keys=True)


def _key_of(row: dict) -> tuple:
    return (row["system"], int(row["num_devices"]), row["scenario"], int(row["seed"]), row["cfg_key"])


def load_completed_runs(results_file: str) -> set:
    done = set()
    if not os.path.exists(results_file):
        return done
    with open(results_file, "r", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("cfg_key"):
                done.add(_key_of(row))
    return done


def append_result_row(row: dict, results_file: str) -> None:
    exists = os.path.exists(results_file)
    with open(results_file, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES, extrasaction="ignore")
        if not exists:
            w.writeheader()
        w.writerow(row)


def run_sweep(results_file: str, models: dict, systems, device_scales=DEVICE_SCALES, scenarios=SCENARIOS,
              seeds=MAIN_SEEDS, traffic_mode: str = "iid", cfg: dict = None, num_intervals: int = NUM_INTERVALS_PER_RUN,
              packet_size_bytes: int = FIXED_PACKET_SIZE_BYTES, bandwidth_mbps: float = FIXED_BANDWIDTH_MBPS,
              tag: str = "sweep", progress_every: int = 100) -> int:
    """Resumable sweep. `cfg` = run_experiment overrides (block_mode, flow_tau, evasion_rho, control_lag,
    wake_energy_j, flow_drop, block_fraction, interval_threat_obs). Returns the number of NEW runs."""
    cfg = dict(cfg or {})
    os.makedirs(os.path.dirname(results_file), exist_ok=True)
    m = models_for(models, traffic_mode)
    cfg_key = make_cfg_key(cfg, traffic_mode)
    completed = load_completed_runs(results_file)
    total = len(systems) * len(device_scales) * len(scenarios) * len(seeds)
    print(f"[{tag}] planned={total}  file already has {len(completed)} runs  -> {results_file}")
    n_new = n_skip = 0
    t0 = time.time()
    for system_name in systems:
        for nd in device_scales:
            for sc in scenarios:
                for seed in seeds:
                    if (system_name, nd, sc, seed, cfg_key) in completed:
                        n_skip += 1
                        continue
                    row = run_experiment(system_name=system_name, models=m, num_devices=nd,
                                         packet_size_bytes=packet_size_bytes, bandwidth_mbps=bandwidth_mbps,
                                         scenario=sc, seed=seed, num_intervals=num_intervals,
                                         traffic_mode=traffic_mode, **cfg)
                    row["sweep"] = tag
                    row["cfg_key"] = cfg_key
                    append_result_row(row, results_file)
                    completed.add((system_name, nd, sc, seed, cfg_key))
                    n_new += 1
                    if n_new % progress_every == 0:
                        el = time.time() - t0
                        left = total - n_new - n_skip
                        print(f"[{tag}] {n_new} new  ({n_new / el:.2f} runs/s)  ~{max(left, 0) * el / n_new / 60:.1f} min left")
    print(f"[{tag}] done: {n_new} new runs in {(time.time() - t0) / 60:.1f} min")
    return n_new


# ------------------------------------------------------------------------------
# The v8 experiment programme (each function = one block of V8_PREREG.md)
# ------------------------------------------------------------------------------
TEMPORAL_SYSTEMS = ["system1_round_robin", "system3_rl_only_ppo", "system4_xgboost_ppo", "system4b_xgboost_ppo_blind",
                    "system5_lstm_xgboost_ppo", "system6_analytic_reactive", "system7_ma_forecast_ppo"]
LAG_COMPARE_SYSTEMS = ["system4_xgboost_ppo", "system5_lstm_xgboost_ppo", "system6_analytic_reactive",
                       "system7_ma_forecast_ppo"]


def sweep_main(models, seeds=MAIN_SEEDS, num_intervals=NUM_INTERVALS_PER_RUN, results_file=None):
    """MAIN: 8 systems x 4 scales x 3 scenarios x seeds, i.i.d. traffic, flow-level mitigation, control_lag = 1."""
    return run_sweep(results_file or results_path("all_results"), models, ALL_SYSTEM_NAMES, seeds=seeds,
                     traffic_mode="iid", cfg={}, num_intervals=num_intervals, tag="main")


def sweep_temporal(models, seeds=MAIN_SEEDS, num_intervals=NUM_INTERVALS_PER_RUN, results_file=None):
    """H3: temporal (autocorrelated) traffic, control_lag = 1."""
    return run_sweep(results_file or results_path("temporal_results"), models, TEMPORAL_SYSTEMS, seeds=seeds,
                     traffic_mode="temporal", cfg={}, num_intervals=num_intervals, tag="temporal_lag1")


def sweep_temporal_lag0(models, seeds=MAIN_SEEDS, num_intervals=NUM_INTERVALS_PER_RUN, results_file=None):
    """H3 comparator: the same temporal traffic with control_lag = 0 (v7 behaviour: instantaneous actuation)."""
    return run_sweep(results_file or results_path("temporal_results"), models, LAG_COMPARE_SYSTEMS, seeds=seeds,
                     traffic_mode="temporal", cfg={"control_lag": 0}, num_intervals=num_intervals, tag="temporal_lag0")


def sweep_real(models, seeds=MAIN_SEEDS, num_intervals=None, results_file=None):
    """H3b / H6 (v9): REAL temporal traffic (mean-1 windows of the real CICIDS2017 benign-load series, held-out test
    days), control_lag = 1. One run = one real window (bank.n_real intervals); seed -> window is fixed in real_series.py."""
    import real_series
    n = real_series.real_run_length() if num_intervals is None else num_intervals
    return run_sweep(results_file or results_path("real_results"), models, TEMPORAL_SYSTEMS, seeds=seeds,
                     traffic_mode="real", cfg={}, num_intervals=n, tag="real_lag1")


def sweep_uniform_comparator(models, seeds=MAIN_SEEDS, num_intervals=NUM_INTERVALS_PER_RUN, results_file=None):
    """H1 comparator: the v7 rule (interval flagged -> drop 70 % of everything) with the SAME PPO and lag."""
    return run_sweep(results_file or results_path("comparator_results"), models,
                     ["system4_xgboost_ppo"], seeds=seeds, traffic_mode="iid",
                     cfg={"block_mode": "uniform", "block_fraction": 0.7}, num_intervals=num_intervals,
                     tag="uniform70")


def sweep_tau(models, taus=(0.1, 0.3, 0.5, 0.7, 0.9), rhos=(0.0, 0.1, 0.3), seeds=SMALL_SEEDS,
              num_intervals=NUM_INTERVALS_PER_RUN, results_file=None):
    """ROC-like trade-off: detector threshold x evasion fraction (S4 only)."""
    f = results_file or results_path("tau_sensitivity")
    n = 0
    for rho in rhos:
        for tau in taus:
            n += run_sweep(f, models, ["system4_xgboost_ppo"], seeds=seeds, traffic_mode="iid",
                           cfg={"flow_tau": tau, "evasion_rho": rho}, num_intervals=num_intervals,
                           tag=f"tau{tau:g}_rho{rho:g}", progress_every=10_000)
    return n


def sweep_wake(models, wakes=(7.5, 15.0), seeds=SMALL_SEEDS, num_intervals=NUM_INTERVALS_PER_RUN, results_file=None):
    """Sensitivity to the wake-up energy (temporal traffic, control_lag = 1)."""
    f = results_file or results_path("wake_sensitivity")
    n = 0
    for w in wakes:
        n += run_sweep(f, models, LAG_COMPARE_SYSTEMS, seeds=seeds, traffic_mode="temporal",
                       cfg={"wake_energy_j": w}, num_intervals=num_intervals, tag=f"wake{w:g}", progress_every=10_000)
    return n


def run_all_experiments(models=None, quick=False):
    models = models or train_all(force=False)
    seeds = [1, 2, 3] if quick else MAIN_SEEDS
    small = [1, 2] if quick else SMALL_SEEDS
    iv = 120 if quick else NUM_INTERVALS_PER_RUN
    sfx = "_v9_quick" if quick else SUFFIX
    sweep_main(models, seeds, iv, results_path("all_results", sfx))
    sweep_uniform_comparator(models, seeds, iv, results_path("comparator_results", sfx))
    sweep_temporal(models, seeds, iv, results_path("temporal_results", sfx))
    sweep_temporal_lag0(models, seeds, iv, results_path("temporal_results", sfx))
    if "load_predictor_real" in models:                          # v9: real-timestamp arm (needs the real-series bank)
        import real_series
        sweep_real(models, seeds, None, results_path("real_results", sfx))
        real_series.get_bank().window_table("test").to_csv(results_path("real_windows", sfx), index=False)
    sweep_tau(models, seeds=small, num_intervals=iv, results_file=results_path("tau_sensitivity", sfx))
    sweep_wake(models, seeds=small, num_intervals=iv, results_file=results_path("wake_sensitivity", sfx))


if __name__ == "__main__":
    run_all_experiments()
