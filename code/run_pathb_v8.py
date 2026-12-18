"""
================================================================================
LAYER 5 — PATH B (v8): NS3 / OFSwitch13 launcher
================================================================================
What Path B is (and is not)
---------------------------
ns-3 models the FORWARDING plane only: IoT devices, CSMA links, OpenFlow 1.3 switches with
a learning controller. There is no fog compute capacity model, no energy model and no ML in
ns-3. Path B therefore shows that the framework's DECISIONS (how many switches stay active,
which flows are blocked) can be enforced on a real OpenFlow data plane, and what that does to
delay and loss of an identical workload. Energy comes from the Path A model only and is
reported next to the NS3 numbers, never measured in NS3.

What changed vs v7 (run_pathb_v7.py)  — the "Path B" defect #6 of the v7 header
-------------------------------------------------------------------------------
 1. Identical offered load for every number of active switches. v7 still differed by ~1 %
    (S1 vs S5), because the start-time jitter used an auto-assigned random stream. v8 fixes the
    stream in C++ (pathb_scenario.cc) and `check_offered_load()` verifies it (must be exactly 0).
 2. Load and loss are counted on the request direction only; loss = (tx-rx)/tx (v7's FlowMonitor
    `lostPackets` was 0 in every v7 run, probably because of its 10 s loss timeout; see the C++ header).
 3. MITIGATION. Flows flagged by the Path A flow detector (same FlowPool, same threshold tau)
    are dropped by OpenFlow ACL rules on their access switch (pathb_scenario_acl.cc). The
    comparison is a 2 x 2 factorial design: switch policy {all 5 switches, PPO-chosen n} x
    ACL {off, on}; "System 1" = 5 switches, no ACL; "System 5" = PPO-chosen n + ACL.
 4. TWO LINK REGIMES. "nominal" = 100 Mbps access links (the v7 setting; nothing congests, so
    delay differences are tiny and loss is 0) and "stress" = 10 Mbps links, where the DDoS
    workload congests the server's access link and the ACL / switch count matter.
 5. MORE REPLICATIONS (default 10 for the factorial, 3 for the count sweep) with paired
    differences (same --RngRun => same workload and same detector flags) and 95 % CIs.
 6. Path A model-based energy of the two decisions is attached for reference.

Prerequisites: pathb_scenario.cc and pathb_scenario_acl.cc must be in
    /content/ns-allinone-3.40/ns-3.40/scratch/
The ACL build is probed once; if it does not compile / run against the installed OFSwitch13
version the ACL cells are skipped with a message (the rest of Path B still runs).
================================================================================
"""
import os
import json
import time
import subprocess
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np

NS3_ROOT = "/content/ns-allinone-3.40/ns-3.40"
OUTPUT_DIR = "/content/pathb_ns3_results_v8"
DRIVE_COPY_DIR = "/content/drive/MyDrive/SDN_Fog_Thesis/results/pathb_v8"

N_FOG_SWITCHES = 5
SCENARIOS = ["normal", "critical_health", "ddos"]
SCENARIO_IDX = {"normal": 0, "critical_health": 1, "ddos": 2}

# Workload (identical for every system / switch count / ACL setting)
BENIGN_FLOWS = 6
ATTACK_FLOWS = 5
ATTACK_INTERVAL_MS = 5.0
BENIGN_BASE_INTERVAL_MS = 50.0
WORKLOAD = {
    "normal":          {"benign_interval_ms": BENIGN_BASE_INTERVAL_MS,        "attack_flows": 0},
    "critical_health": {"benign_interval_ms": BENIGN_BASE_INTERVAL_MS / 1.5,  "attack_flows": 0},
    "ddos":            {"benign_interval_ms": BENIGN_BASE_INTERVAL_MS,        "attack_flows": ATTACK_FLOWS},
}
LINK_RATES_MBPS = {"nominal": 100.0, "stress": 10.0}

# Detection / control latency before the ACL is installed (assumption, stated in the paper):
# one decision interval of the detector + one interval of control lag (CONTROL_LAG = 1).
ACL_DELAY_S = 2.0

SYSTEM_A_NAMES = {"system1": "system1_round_robin", "system5": "system5_lstm_xgboost_ppo"}
CONFIGS = [  # (system_mode, acl)
    ("system1", 0),   # System 1 : all 5 switches, no mitigation
    ("system1", 1),   # ablation : all 5 switches + ACL
    ("system5", 0),   # ablation : PPO-chosen n switches, no ACL
    ("system5", 1),   # System 5 : PPO-chosen n switches + ACL
]

_ACL_AVAILABLE: Optional[bool] = None


# ==============================================================================
# 1. Decisions from Path A
# ==============================================================================
def ppo_switch_counts(models: dict, reference_scale: int = 200, seeds=range(1, 11),
                      intervals: int = 300, system: str = SYSTEM_A_NAMES["system5"]) -> Dict:
    """Roll out the Path A policy on the Path A generator at `reference_scale` devices for each
    scenario; the mean number of active nodes is mapped 1:1 onto active switches (0..n-1).
    Returns {scenario: {"mean", "n", "hist"}} plus the Path A model-based energy / EDP of the
    policy and of the all-nodes-on round-robin baseline at the same scale."""
    import experiment_runner as er
    out = {}
    for scenario in SCENARIOS:
        shares = []
        ref = {"system1": [], "system5": []}
        for seed in seeds:
            r5 = er.run_experiment(system, models, reference_scale, 512, 1000, scenario, seed,
                                   num_intervals=intervals)
            shares.append([r5[f"active_share_{k}"] for k in range(1, N_FOG_SWITCHES + 1)])
            ref["system5"].append((r5["energy_joules"], r5["edp_pw"], r5["benign_goodput"]))
            r1 = er.run_experiment(SYSTEM_A_NAMES["system1"], models, reference_scale, 512, 1000,
                                   scenario, seed, num_intervals=intervals)
            ref["system1"].append((r1["energy_joules"], r1["edp_pw"], r1["benign_goodput"]))
        hist = np.mean(np.asarray(shares), axis=0)
        mean_active = float(np.dot(hist, np.arange(1, N_FOG_SWITCHES + 1)))
        out[scenario] = {
            "mean": mean_active,
            "n": int(min(max(round(mean_active), 1), N_FOG_SWITCHES)),
            "hist": {int(k + 1): float(v) for k, v in enumerate(hist)},
            "path_a_model": {
                s: {"energy_joules": float(np.mean([x[0] for x in v])),
                    "edp_pw": float(np.mean([x[1] for x in v])),
                    "benign_goodput": float(np.mean([x[2] for x in v]))}
                for s, v in ref.items()},
        }
    return out


def flow_flags(models: dict, scenario: str, rep: int, tau: float = None, evasion_rho: float = 0.0) -> Dict:
    """Detector decision for the NS3 flows of one replication, from the Path A FlowPool: each of
    the 6 benign (+5 attack) flows gets the score of a held-out pool flow of the same class and
    similar packet rate. Identical for every system / switch count / ACL setting of that
    (scenario, rep) -> paired comparison."""
    import experiment_runner as er
    pool = models.get("flow_pool")
    if pool is None:
        return {"benign": [], "attack": [], "available": False}
    tau = er.FLOW_TAU if tau is None else tau
    w = WORKLOAD[scenario]
    b_pps = 1000.0 / w["benign_interval_ms"]
    a_pps = 1000.0 / ATTACK_INTERVAL_MS
    n_att = w["attack_flows"]
    rates = np.array([b_pps] * BENIGN_FLOWS + [a_pps] * n_att, dtype=float)
    labels = np.array([0] * BENIGN_FLOWS + [1] * n_att, dtype=int)
    rng = np.random.default_rng([int(rep), 4243, SCENARIO_IDX[scenario]])
    scores = pool.score_flows(rates, labels, rng, evasion_rho)
    flagged = scores > tau
    return {"benign": [int(i) for i in range(BENIGN_FLOWS) if flagged[i]],
            "attack": [int(i) for i in range(n_att) if flagged[BENIGN_FLOWS + i]],
            "available": True}


# ==============================================================================
# 2. One NS3 run
# ==============================================================================
def acl_available(timeout: int = 900) -> bool:
    """Probe the ACL build once (compile + a 4 s run with one drop rule)."""
    global _ACL_AVAILABLE
    if _ACL_AVAILABLE is not None:
        return _ACL_AVAILABLE
    arg = ("scratch/pathb_scenario_acl --activeSwitches=0,1 --scenario=ddos --benignFlows=2 "
           "--attackFlows=2 --acl=1 --aclDelayS=0.5 --flaggedAttack=0 --duration=4 --RngRun=1 --anim=0")
    try:
        res = subprocess.run(["./ns3", "run", arg], cwd=NS3_ROOT, capture_output=True, text=True,
                             timeout=timeout)
        ok = (res.returncode == 0) and ("RESULT_OK" in res.stdout) and ("ACL: 1 drop rule" in res.stdout)
        if not ok:
            print("[NS3] ACL build probe FAILED (rc=%s). stderr tail:\n%s" % (res.returncode, res.stderr[-1200:]))
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"[NS3] ACL build probe raised {type(e).__name__}: {e}")
    _ACL_AVAILABLE = bool(ok)
    print(f"[NS3] OpenFlow ACL build available: {_ACL_AVAILABLE}")
    return _ACL_AVAILABLE


def run_cpp_scenario(system_mode: str, scenario: str, active_switches: List[int], rep: int,
                     duration: float = 10.0, tag: str = "main", timeout: int = 900,
                     link: str = "nominal", acl: int = 0, flags: Optional[Dict] = None) -> Dict:
    w = WORKLOAD[scenario]
    active_csv = ",".join(str(i) for i in active_switches)
    run_id = f"{tag}_{link}_{system_mode}_acl{acl}_{scenario}_n{len(active_switches)}_rep{rep}"
    run_dir = os.path.join(OUTPUT_DIR, run_id)
    os.makedirs(run_dir, exist_ok=True)
    flags = flags or {"benign": [], "attack": []}
    program = "scratch/pathb_scenario_acl" if acl else "scratch/pathb_scenario"
    arg = (f"{program} "
           f"--activeSwitches={active_csv} --scenario={scenario} "
           f"--benignFlows={BENIGN_FLOWS} --benignIntervalMs={w['benign_interval_ms']:.4f} "
           f"--attackFlows={w['attack_flows']} --attackIntervalMs={ATTACK_INTERVAL_MS} "
           f"--linkRateMbps={LINK_RATES_MBPS[link]} --RngRun={rep} --duration={duration} --anim=0")
    if acl:
        arg += f" --acl=1 --aclDelayS={ACL_DELAY_S}"
        if flags["benign"]:
            arg += " --flaggedBenign=" + ",".join(str(i) for i in flags["benign"])
        if flags["attack"]:
            arg += " --flaggedAttack=" + ",".join(str(i) for i in flags["attack"])
    t0 = time.time()
    res = subprocess.run(["./ns3", "run", arg], cwd=NS3_ROOT, capture_output=True, text=True, timeout=timeout)
    elapsed = time.time() - t0
    ok = (res.returncode == 0) and ("RESULT_OK" in res.stdout)
    stats = {}
    for line in res.stdout.splitlines():
        if "STATS_JSON" in line:
            try:
                stats = json.loads(line.split("STATS_JSON", 1)[1].strip())
            except json.JSONDecodeError:
                print(f"[NS3] WARNING: could not parse STATS_JSON: {line[:200]}")
    if not ok:
        print(f"[NS3] {run_id} FAILED (rc={res.returncode}). stderr tail:\n{res.stderr[-1500:]}")
    result = {
        "run_id": run_id, "tag": tag, "link": link, "system_mode": system_mode, "acl": int(acl),
        "scenario": scenario, "rep": rep, "active_switches": active_switches,
        "n_active": len(active_switches),
        "flagged_benign": flags["benign"], "flagged_attack": flags["attack"],
        "workload": {"benign_flows": BENIGN_FLOWS, **w, "attack_interval_ms": ATTACK_INTERVAL_MS,
                     "link_rate_mbps": LINK_RATES_MBPS[link]},
        "elapsed_sec": elapsed, "status": "success" if ok else "failed", "stats": stats,
        "timestamp": datetime.now().isoformat(),
    }
    with open(os.path.join(run_dir, "result.json"), "w") as f:
        json.dump(result, f, indent=2)
    return result


# ==============================================================================
# 3. Experiment drivers
# ==============================================================================
def run_main_comparison(models: dict, reps: int = 10, duration: float = 10.0,
                        reference_scale: int = 200, links=("nominal", "stress")) -> Dict:
    """2 x 2 factorial (switch policy x ACL) x 3 scenarios x link regimes x `reps` replications."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    counts = ppo_switch_counts(models, reference_scale=reference_scale)
    print(f"PPO-generated active-switch counts (Path A rollout, scale {reference_scale}):")
    for sc, c in counts.items():
        print(f"  {sc:16s} mean active nodes = {c['mean']:.2f} -> {c['n']} switches   "
              f"share of intervals by count: " + ", ".join(f"n={k}: {v:.0%}" for k, v in c['hist'].items() if v > 0))
    have_acl = acl_available()
    all_runs = []
    for link in links:
        for scenario in SCENARIOS:
            for system_mode, acl in CONFIGS:
                if acl and not have_acl:
                    continue
                n = N_FOG_SWITCHES if system_mode == "system1" else counts[scenario]["n"]
                sw = list(range(n))
                for rep in range(1, reps + 1):
                    flags = flow_flags(models, scenario, rep) if acl else None
                    r = run_cpp_scenario(system_mode, scenario, sw, rep, duration, tag="main",
                                         link=link, acl=acl, flags=flags)
                    all_runs.append(r)
                    s = r["stats"]
                    print(f"  {r['run_id']:62s} {r['status']:7s} "
                          f"benign delay={s.get('benign_mean_delay_sec', float('nan'))*1000:8.3f} ms  "
                          f"benign loss={s.get('benign_loss_ratio', float('nan')):.3%}  "
                          f"attack loss={s.get('attack_loss_ratio', float('nan')):.3%}")
    payload = {"ppo_counts": counts, "acl_available": have_acl, "acl_delay_s": ACL_DELAY_S, "runs": all_runs}
    with open(os.path.join(OUTPUT_DIR, "pathb_main_runs.json"), "w") as f:
        json.dump(payload, f, indent=2)
    _write_compat_summary(all_runs)
    return payload


def run_count_sweep(reps: int = 3, duration: float = 10.0, counts=(1, 2, 3, 4, 5),
                    links=("nominal", "stress")) -> List[Dict]:
    """Delay / loss vs number of ACTIVE switches (same workload, no ACL), per scenario and link
    regime. Independent of any single PPO decision."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    runs = []
    for link in links:
        for scenario in SCENARIOS:
            for n in counts:
                for rep in range(1, reps + 1):
                    runs.append(run_cpp_scenario("sweep", scenario, list(range(n)), rep, duration,
                                                 tag="sweep", link=link, acl=0))
    with open(os.path.join(OUTPUT_DIR, "pathb_count_sweep.json"), "w") as f:
        json.dump(runs, f, indent=2)
    return runs


# ==============================================================================
# 4. Summaries
# ==============================================================================
def runs_to_frame(runs: List[Dict]):
    import pandas as pd
    rows = []
    for r in runs:
        if r["status"] != "success":
            continue
        rows.append({"tag": r["tag"], "link": r["link"], "system": r["system_mode"], "acl": r["acl"],
                     "scenario": r["scenario"], "n_active": r["n_active"], "rep": r["rep"],
                     "n_flagged_benign": len(r["flagged_benign"]), "n_flagged_attack": len(r["flagged_attack"]),
                     **r["stats"]})
    return pd.DataFrame(rows)


def check_offered_load(df) -> Dict:
    """Offered load (request packets) must be IDENTICAL for every configuration of the same
    (link, scenario, rep). v7 violated this by ~1 %."""
    g = df.groupby(["link", "scenario", "rep"])
    spread_b = g["benign_tx"].agg(lambda x: x.max() - x.min())
    spread_a = g["attack_tx"].agg(lambda x: x.max() - x.min())
    return {"max_benign_tx_spread": float(spread_b.max()), "max_attack_tx_spread": float(spread_a.max()),
            "identical": bool(spread_b.max() == 0 and spread_a.max() == 0)}


def label_config(system: str, acl: int) -> str:
    return {("system1", 0): "S1: 5 sw, no ACL", ("system1", 1): "5 sw + ACL",
            ("system5", 0): "PPO n sw, no ACL", ("system5", 1): "S5: PPO n sw + ACL"}[(system, int(acl))]


def summarize_main(runs: List[Dict], out_dir: str = None):
    """Mean / std per configuration and paired differences (S5 - S1 and the two ablations) with
    95 % CIs over replications. Prints and returns (summary_df, paired_df, load_check)."""
    import pandas as pd
    from scipy import stats as st
    df = runs_to_frame([r for r in runs if r["tag"] == "main"])
    if df.empty:
        print("Path B: no successful main runs.")
        return df, pd.DataFrame(), {}
    df["config"] = [label_config(s, a) for s, a in zip(df["system"], df["acl"])]
    metrics = ["benign_mean_delay_sec", "benign_loss_ratio", "benign_unflagged_loss_ratio",
               "benign_flagged_loss_ratio", "attack_loss_ratio", "benign_throughput_kbps", "benign_tx", "attack_tx"]
    metrics = [m for m in metrics if m in df.columns]
    summary = df.groupby(["link", "scenario", "config", "n_active"])[metrics + ["n_flagged_benign", "n_flagged_attack"]] \
                .agg(["mean", "std"])
    load = check_offered_load(df)
    print("\nPath B v8 — per configuration (mean / std over replications)")
    print(summary.to_string())
    print(f"\nOffered-load identity check (benign/attack request packets, same link+scenario+rep): {load}")

    pairs = [("S5: PPO n sw + ACL", "S1: 5 sw, no ACL"),      # headline
             ("PPO n sw, no ACL", "S1: 5 sw, no ACL"),          # switch policy only
             ("5 sw + ACL", "S1: 5 sw, no ACL"),                # ACL only
             ("S5: PPO n sw + ACL", "PPO n sw, no ACL")]        # ACL given PPO's n
    rows = []
    for (a, b) in pairs:
        for (link, scenario), g in df.groupby(["link", "scenario"]):
            pa = g[g["config"] == a].set_index("rep")
            pb = g[g["config"] == b].set_index("rep")
            common = pa.index.intersection(pb.index)
            if len(common) < 2:
                continue
            for m in ["benign_mean_delay_sec", "benign_loss_ratio", "attack_loss_ratio"]:
                d = (pa.loc[common, m] - pb.loc[common, m]).to_numpy(dtype=float)
                mean, sd = float(d.mean()), float(d.std(ddof=1))
                se = sd / np.sqrt(len(d))
                tcrit = st.t.ppf(0.975, len(d) - 1)
                rows.append({"link": link, "scenario": scenario, "A": a, "B": b, "metric": m, "n_reps": len(d),
                             "mean_diff_A_minus_B": mean, "ci95_lo": mean - tcrit * se, "ci95_hi": mean + tcrit * se,
                             "mean_B": float(pb.loc[common, m].mean())})
    paired = pd.DataFrame(rows)
    if len(paired):
        show = paired[(paired["A"] == pairs[0][0]) & (paired["B"] == pairs[0][1])]
        print("\nPath B v8 — headline paired difference (S5 - S1), 95 % CI over replications")
        print(show.to_string(index=False))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        summary.to_csv(os.path.join(out_dir, "pathb_v8_summary.csv"))
        paired.to_csv(os.path.join(out_dir, "pathb_v8_paired.csv"), index=False)
        with open(os.path.join(out_dir, "pathb_v8_load_check.json"), "w") as f:
            json.dump(load, f, indent=2)
    return summary, paired, load


def summarize_sweep(runs: List[Dict], out_dir: str = None):
    df = runs_to_frame([r for r in runs if r["tag"] == "sweep"])
    if df.empty:
        return df
    cols = [c for c in ["benign_mean_delay_sec", "benign_loss_ratio", "attack_loss_ratio"] if c in df.columns]
    g = df.groupby(["link", "scenario", "n_active"])[cols].agg(["mean", "std"])
    print("\nPath B v8 — delay / loss vs number of active switches (no ACL)")
    print(g.to_string())
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        g.to_csv(os.path.join(out_dir, "pathb_v8_count_sweep.csv"))
    return g


def _write_compat_summary(runs: List[Dict]) -> None:
    """all_pathb_results.json in the structure plot_results.py (Fig. 8) expects:
    {"system1_<scenario>": {"stats": {...means...}, "active_switches": [...]}, ...}.
    Uses the nominal link; system1 = all switches/no ACL, system5 = PPO n + ACL (or PPO n without ACL
    if the ACL build is unavailable)."""
    import pandas as pd
    df = runs_to_frame([r for r in runs if r["tag"] == "main" and r["link"] == "nominal"])
    if df.empty:
        return
    use_acl = {"system1": 0, "system5": 1 if (df[(df["system"] == "system5")]["acl"] == 1).any() else 0}
    summary = {}
    for (system, scenario), g in df.groupby(["system", "scenario"]):
        g = g[g["acl"] == use_acl[system]]
        if g.empty:
            continue
        sw = [r for r in runs if r["tag"] == "main" and r["link"] == "nominal" and r["system_mode"] == system
              and r["scenario"] == scenario and r["acl"] == use_acl[system]][0]["active_switches"]
        summary[f"{system}_{scenario}"] = {
            "active_switches": sw, "status": "success",
            "stats": {k: float(g[k].mean()) for k in g.columns
                      if k not in ("tag", "link", "system", "scenario", "n_active", "rep", "acl") and g[k].dtype != object},
        }
    with open(os.path.join(OUTPUT_DIR, "all_pathb_results.json"), "w") as f:
        json.dump(summary, f, indent=2)
    try:
        os.makedirs(DRIVE_COPY_DIR, exist_ok=True)
        with open(os.path.join(DRIVE_COPY_DIR, "all_pathb_results.json"), "w") as f:
            json.dump(summary, f, indent=2)
    except OSError as e:
        print(f"[Path B] could not copy to Drive: {e}")
