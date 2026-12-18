"""
agent_variance_v8.py -- how much of the System-4 result depends on WHICH PPO agent was trained?

v6 reported one agent (a defect); v7 added a 30-agent study of the bandit environment. v8's headline agents
(aware / threat-blind) are trained once with seed 20001, so this module trains K more pairs of agents on the same
transitions with different seeds, re-runs System 4 (aware) and System 4b (blind) end-to-end with each pair and
reports the spread BETWEEN agents next to the spread between traffic seeds.

ROBUSTNESS ANALYSIS R1 (descriptive, no decision rule; see V8_PREREG.md, addendum).
"""
import os
import json
import numpy as np
import pandas as pd

import train_models as tm
import experiment_runner as er
import analysis_v8 as an

AGENT_SEED0 = 21000       # agent k uses seed AGENT_SEED0 + k  (disjoint from training 20001+, series and eval seeds)
SYSTEMS = ("system4_xgboost_ppo", "system4b_xgboost_ppo_blind")


def run_agent_variance(models: dict, out_csv: str, n_agents: int = 5, eval_seeds=range(1001, 1011),
                       scales=(100, 400), scenarios=("normal", "critical_health", "ddos"),
                       num_intervals: int = 900, total_timesteps: int = None, traffic_mode: str = "iid") -> pd.DataFrame:
    pool = models["flow_pool"]
    done = set()
    if os.path.exists(out_csv):
        prev = pd.read_csv(out_csv)
        done = set(prev["agent_seed"].unique())
    tr = tm.get_transitions(pool)
    use_rows = []
    for k in range(1, n_agents + 1):
        seed = AGENT_SEED0 + k
        if seed in done:
            continue
        aware = tm.train_and_save_ppo_transition(pool, mask_threat=False, seed=seed, tag=f"_agent{seed}",
                                                 total_timesteps=total_timesteps)
        blind = tm.train_and_save_ppo_transition(pool, mask_threat=True, seed=seed, tag=f"_agent{seed}",
                                                 total_timesteps=total_timesteps)
        m = dict(models)
        m["ppo_orchestrator"], m["ppo_blind"] = aware, blind
        rows = []
        for system in SYSTEMS:
            for scale in scales:
                for scen in scenarios:
                    for s in eval_seeds:
                        r = er.run_experiment(system, m, scale, 512, 1000, scen, s, num_intervals=num_intervals,
                                              traffic_mode=traffic_mode)
                        rows.append({"agent_seed": seed, "system": system, "num_devices": scale, "scenario": scen,
                                     "seed": s, "edp_pw": r["edp_pw"], "energy_joules": r["energy_joules"],
                                     "benign_goodput": r["benign_goodput"], "overloaded_fraction": r["overloaded_fraction"],
                                     "mean_active_nodes": r["mean_active_nodes"]})
        df = pd.DataFrame(rows)
        df.to_csv(out_csv, mode="a", header=not os.path.exists(out_csv), index=False)
        try:
            u = an.ppo_threat_use(aware, blind, an.heldout_transitions(pool))
            u["agent_seed"] = seed
            use_rows.append(u)
        except Exception as e:  # noqa: BLE001
            print(f"[agent variance] threat-use check failed for agent {seed}: {e}")
        print(f"[agent variance] agent {seed} done")
    if use_rows:
        p = out_csv.replace(".csv", "_threat_use.csv")
        pd.DataFrame(use_rows).to_csv(p, mode="a", header=not os.path.exists(p), index=False)
    return pd.read_csv(out_csv)


def summarize_agent_variance(df: pd.DataFrame) -> dict:
    """(1) spread of the per-agent mean edp_pw (between agents) vs spread over traffic seeds within an agent;
    (2) how many agents are 'collapsed' (same mean active nodes in all three scenarios at 400 devices);
    (3) in DDoS, the share of agents for which the threat-aware agent has lower mean edp_pw than its blind twin."""
    out = {}
    g = df.groupby(["system", "num_devices", "scenario", "agent_seed"])["edp_pw"].agg(["mean", "std"]).reset_index()
    rows = []
    for (system, scale, scen), t in g.groupby(["system", "num_devices", "scenario"]):
        rows.append({"system": system, "num_devices": scale, "scenario": scen, "n_agents": len(t),
                     "mean_over_agents": t["mean"].mean(), "sd_between_agents": t["mean"].std(ddof=1),
                     "mean_sd_within_agent_over_seeds": t["std"].mean(),
                     "cv_between_agents": (t["mean"].std(ddof=1) / t["mean"].mean()) if t["mean"].mean() else np.nan})
    out["spread"] = pd.DataFrame(rows)
    a = df[(df["system"] == SYSTEMS[0]) & (df["num_devices"] == df["num_devices"].max())]
    na = a.groupby(["agent_seed", "scenario"])["mean_active_nodes"].mean().unstack("scenario")
    out["collapsed_agents"] = int(((na.max(axis=1) - na.min(axis=1)) < 0.05).sum())
    out["n_agents"] = int(na.shape[0])
    d = df[df["scenario"] == "ddos"].groupby(["agent_seed", "system"])["edp_pw"].mean().unstack("system")
    if set(SYSTEMS) <= set(d.columns):
        out["ddos_aware_better_share"] = float((d[SYSTEMS[0]] < d[SYSTEMS[1]]).mean())
        out["ddos_aware_over_blind_ratio_median"] = float((d[SYSTEMS[0]] / d[SYSTEMS[1]]).median())
    return out
