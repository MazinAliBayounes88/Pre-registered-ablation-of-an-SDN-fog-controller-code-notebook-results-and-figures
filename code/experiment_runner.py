import os
import numpy as np

from fog_node import FogNode
from sdn_controller import SDNController, LoadBalancingPolicy
from round_robin_baseline import RoundRobinPolicy
from traffic_generator import TrafficGenerator, make_traffic_generator
from energy_delay_model import NodeState, calculate_utilization, calculate_power, calculate_delay

# ==============================================================================
# v8 CHANGE LOG (experiment_runner.py)   -- see V8_PREREG.md for the decision rules
# ------------------------------------------------------------------------------
#  1. BLOCK_MODE "flow" (new default): the mitigation drops ONLY the flows whose
#     flow-level XGBoost score exceeds FLOW_TAU (flow_pool.py). Benign flows that
#     are flagged are real false positives; attack flows that are not flagged are
#     real misses. "uniform" (v7's 70 % interval rule) and "oracle_selective" are
#     kept as comparators and behave EXACTLY as in v7.
#  2. The PPO threat observation is the FLAGGED SHARE of the offered load (flow mode)
#     or the interval threat score (v7 modes).
#  3. CONTROL_LAG = 1 (new default): the node set used in interval t is chosen from
#     information available at the end of interval t-1 (telemetry + decision +
#     actuation take one interval). CONTROL_LAG = 0 reproduces v7 (the decision sees
#     the current interval). With lag, S4 sizes on the last admitted load (a
#     persistence forecast), S5 on the LSTM forecast of the next load, S7 on a
#     moving-average forecast, S6 on the closed-form n* of the last admitted load.
#  4. WAKE_ENERGY_J: optional energy charged per node that goes sleep -> active (0 = v7).
#  5. New reference systems: system6_analytic_reactive, system7_ma_forecast_ppo and
#     system4b_xgboost_ppo_blind (PPO trained with the threat input masked).
#  6. New metrics: benign_pkts_delivered, energy_per_benign_kpkt_j, edp_pw_per_goodput,
#     mean_flagged_share, n_wake_events; tp/fp/fn/tn are FLOW counts in flow mode.
#  Everything else (aggregate load, energy/delay model, v7 delay conventions, oracle
#  shadow controller, forecast diagnostics) is unchanged.
# ------------------------------------------------------------------------------
# v7 CHANGE LOG (kept for reference)
#  - block fraction / threshold / mode are run-time knobs; oracle_selective upper bound;
#    ground-truth logging (benign goodput, benign block rate, attack pass rate);
#    packet-weighted and active-node delay conventions; same-load n* oracle;
#    forecast diagnostics (LSTM vs persistence / moving average / running mean);
#    traffic_mode="temporal".
# ==============================================================================

N_NODES = 5
NODE_CAPACITY_PPS = 20000
INTERVAL_DURATION_SEC = 1.0
NUM_INTERVALS_PER_RUN = 900  # matches the methodology's per-run interval count

# ---- interval-level (v7) mitigation knobs -----------------------------------
THREAT_BLOCK_THRESHOLD = 0.5
THREAT_BLOCK_FRACTION = 0.7  # fraction of offered load blocked once an interval is flagged ("uniform")
BLOCK_MODE = "flow"          # "flow" (v8) | "uniform" (v7) | "oracle_selective" (upper bound)

# ---- v8 knobs ----------------------------------------------------------------
FLOW_TAU = 0.5       # flow is flagged when its detector score > FLOW_TAU
FLOW_DROP = 1.0      # fraction of a FLAGGED flow's rate that is dropped (1.0 = ACL drop)
EVASION_RHO = 0.0    # fraction of attack flows whose features are drawn from benign flows
CONTROL_LAG = 1      # 0 = decision sees the current interval (v7); 1 = decision from the previous interval
WAKE_ENERGY_J = 0.0  # Joules per node that wakes up (sleep -> active)
INTERVAL_THREAT_OBS = "flag"   # interval modes only: PPO threat input = "flag" (0/1, comparable to the flagged share) | "score" (v7)

SYSTEM_NAMES = [
    "system1_round_robin",
    "system2_ml_only_xgboost",
    "system3_rl_only_ppo",
    "system4_xgboost_ppo",
    "system5_lstm_xgboost_ppo",
]
EXTRA_SYSTEM_NAMES = [
    "system4b_xgboost_ppo_blind",
    "system6_analytic_reactive",
    "system7_ma_forecast_ppo",
]
ALL_SYSTEM_NAMES = SYSTEM_NAMES + EXTRA_SYSTEM_NAMES
DETECTOR_SYSTEMS = ("system2_ml_only_xgboost", "system4_xgboost_ppo", "system5_lstm_xgboost_ppo",
                    "system4b_xgboost_ppo_blind", "system6_analytic_reactive", "system7_ma_forecast_ppo")


def cfg_tag() -> str:
    """Compact echo of the v8 knobs; part of the resume key and of every result row."""
    return (f"lag{int(CONTROL_LAG)}|tau{FLOW_TAU:g}|rho{EVASION_RHO:g}|w{WAKE_ENERGY_J:g}|drop{FLOW_DROP:g}"
            f"|obs{INTERVAL_THREAT_OBS}")


# ==============================================================================
# Shared admission logic (identical for every detector system)
# ==============================================================================
def _apply_blocking(policy, threat_score: float, offered_rate_pps: float, context: dict) -> float:
    """v7 INTERVAL-LEVEL blocking ("uniform" / "oracle_selective"), unchanged."""
    flagged = threat_score > THREAT_BLOCK_THRESHOLD
    policy.last_threat_score = float(threat_score)
    policy.last_flagged = bool(flagged)

    if not flagged:
        policy.last_pass_rate = 1.0
        policy.last_pass_benign = 1.0
        policy.last_pass_attack = 1.0
        return offered_rate_pps

    keep = 1.0 - THREAT_BLOCK_FRACTION
    if BLOCK_MODE == "oracle_selective":
        benign = float(context.get("benign_rate_pps", offered_rate_pps))
        attack = float(context.get("attack_rate_pps", 0.0))
        effective = benign + attack * keep
        policy.last_pass_benign = 1.0
        policy.last_pass_attack = keep
        policy.last_pass_rate = (effective / offered_rate_pps) if offered_rate_pps > 0 else 1.0
        return effective

    policy.last_pass_rate = keep
    policy.last_pass_benign = keep
    policy.last_pass_attack = keep
    return offered_rate_pps * keep


def _score(threat_scorer, offered_rate_pps: float, context: dict) -> float:
    byte_rate_bps = context.get("byte_rate_bps", offered_rate_pps * 512 * 8)
    return threat_scorer.score(
        offered_rate_pps, byte_rate_bps,
        context["bandwidth_mbps"], context["packet_size_bytes"], context["num_devices"],
    )


def _init_detector_state(policy):
    policy.last_pass_rate = 1.0
    policy.last_pass_benign = 1.0
    policy.last_pass_attack = 1.0
    policy.last_flagged = False
    policy.last_threat_score = 0.0
    policy.last_flagged_share = 0.0
    policy.conf = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}      # FLOW counts (flow mode)
    policy.flagged_share_sum = 0.0
    policy.n_admit_calls = 0


def _admit_flow(policy, offered_rate_pps: float, context: dict):
    """v8 flow-level admission. Returns (admitted_rate_pps, threat_observation)."""
    fr = context["flow_rate"]
    fl = context["flow_label"]
    sc = context["flow_score"]
    flagged = sc > FLOW_TAU
    ben = fl == 0
    c = policy.conf
    c["tp"] += int(np.count_nonzero(flagged & ~ben))
    c["fp"] += int(np.count_nonzero(flagged & ben))
    c["fn"] += int(np.count_nonzero(~flagged & ~ben))
    c["tn"] += int(np.count_nonzero(~flagged & ben))
    policy.n_admit_calls += 1
    if not flagged.any():
        policy.last_pass_rate = policy.last_pass_benign = policy.last_pass_attack = 1.0
        policy.last_flagged = False
        policy.last_flagged_share = 0.0
        policy.last_threat_score = 0.0
        return offered_rate_pps, 0.0
    keep = 1.0 - FLOW_DROP * flagged
    adm = fr * keep
    b_off = float(fr[ben].sum()); a_off = float(fr[~ben].sum())
    b_adm = float(adm[ben].sum()); a_adm = float(adm[~ben].sum())
    eff = b_adm + a_adm
    policy.last_pass_benign = (b_adm / b_off) if b_off > 0 else 1.0
    policy.last_pass_attack = (a_adm / a_off) if a_off > 0 else 1.0
    policy.last_pass_rate = (eff / offered_rate_pps) if offered_rate_pps > 0 else 1.0
    share = float(fr[flagged].sum() / offered_rate_pps) if offered_rate_pps > 0 else 0.0
    policy.last_flagged = True
    policy.last_flagged_share = share
    policy.last_threat_score = share
    policy.flagged_share_sum += share
    return eff, share


def _admit(policy, offered_rate_pps: float, context: dict):
    """Dispatch on BLOCK_MODE. Returns (admitted_rate_pps, threat_observation)."""
    if BLOCK_MODE == "flow":
        return _admit_flow(policy, offered_rate_pps, context)
    s = _score(policy.threat_scorer, offered_rate_pps, context)
    eff = _apply_blocking(policy, s, offered_rate_pps, context)
    policy.n_admit_calls += 1
    policy.flagged_share_sum += 1.0 if policy.last_flagged else 0.0
    return eff, (float(s) if INTERVAL_THREAT_OBS == "score" else float(policy.last_flagged))


def _alloc(nodes: list, n_active: int, rate: float) -> dict:
    n_active = int(max(1, min(n_active, len(nodes))))
    ids = [nd.node_id for nd in nodes]
    return {"allocations": {nid: rate / n_active for nid in ids[:n_active]},
            "sleep_node_ids": ids[n_active:]}


def _lagged(policy, n_from_current_obs: int) -> int:
    """CONTROL_LAG = 1: use the node count decided at the END of the previous interval and store
    the one computed from this interval's observation for the next one. CONTROL_LAG = 0: use it now."""
    if CONTROL_LAG:
        use = policy._pending_n
        policy._pending_n = int(n_from_current_obs)
        return use
    return int(n_from_current_obs)


# ==============================================================================
# System 2: ML-Only Policy (detector only, no PPO) -- all nodes stay active
# ==============================================================================
class MLOnlyPolicy(LoadBalancingPolicy):
    has_detector = True

    def __init__(self, threat_scorer=None):
        self.threat_scorer = threat_scorer
        _init_detector_state(self)

    def decide(self, nodes: list, offered_rate_pps: float, context: dict) -> dict:
        eff, _ = _admit(self, offered_rate_pps, context)
        n_nodes = len(nodes)
        share = eff / n_nodes if n_nodes else 0.0
        return {"allocations": {nd.node_id: share for nd in nodes}, "sleep_node_ids": []}


# ==============================================================================
# System 3: RL-Only Policy (PPO only, no detector)
# ==============================================================================
class RLOnlyPolicy(LoadBalancingPolicy):
    has_detector = False

    def __init__(self, ppo_orchestrator):
        self.ppo_orchestrator = ppo_orchestrator
        self.last_pass_rate = 1.0
        self._pending_n = N_NODES

    def decide(self, nodes: list, offered_rate_pps: float, context: dict) -> dict:
        n_cur = self.ppo_orchestrator.n_active_for(offered_rate_pps, 0.0)
        return _alloc(nodes, _lagged(self, n_cur), offered_rate_pps)


# ==============================================================================
# System 4 (and 4b): detector + PPO (4b: the PPO was trained with the threat input masked)
# ==============================================================================
class XGBoostPPOPolicy(LoadBalancingPolicy):
    has_detector = True

    def __init__(self, threat_scorer, ppo_orchestrator):
        self.threat_scorer = threat_scorer
        self.ppo_orchestrator = ppo_orchestrator
        self._pending_n = N_NODES
        _init_detector_state(self)

    def decide(self, nodes: list, offered_rate_pps: float, context: dict) -> dict:
        eff, thr = _admit(self, offered_rate_pps, context)
        n_cur = self.ppo_orchestrator.n_active_for(eff, thr)
        return _alloc(nodes, _lagged(self, n_cur), eff)


# ==============================================================================
# System 5: LSTM forecast + detector + PPO
# ==============================================================================
class LSTMXGBoostPPOPolicy(LoadBalancingPolicy):
    has_detector = True

    def __init__(self, threat_scorer, ppo_orchestrator, load_predictor):
        self.threat_scorer = threat_scorer
        self.ppo_orchestrator = ppo_orchestrator
        self.load_predictor = load_predictor
        self.rate_history = []
        self._pending_n = N_NODES
        _init_detector_state(self)
        # EMA smoothing of the LSTM output (v6/v7, kept)
        self._predicted_rate_ema = None
        self._ema_alpha = 0.3
        self._eff_log = []
        self._raw_pred_log = []
        self._ema_pred_log = []

    def _update_and_get_smoothed_prediction(self, predicted_next_rate: float) -> float:
        if self._predicted_rate_ema is None:
            self._predicted_rate_ema = predicted_next_rate
        else:
            self._predicted_rate_ema = (self._ema_alpha * predicted_next_rate
                                        + (1 - self._ema_alpha) * self._predicted_rate_ema)
        return self._predicted_rate_ema

    def decide(self, nodes: list, offered_rate_pps: float, context: dict) -> dict:
        eff, thr = _admit(self, offered_rate_pps, context)
        self.rate_history.append(eff)
        if len(self.rate_history) > self.load_predictor.window_size:
            self.rate_history.pop(0)
        predicted_next_rate = self.load_predictor.predict_next(self.rate_history)
        smoothed = self._update_and_get_smoothed_prediction(predicted_next_rate)
        self._eff_log.append(float(eff))
        self._raw_pred_log.append(float(predicted_next_rate))
        self._ema_pred_log.append(float(smoothed))
        n_cur = self.ppo_orchestrator.n_active_for(smoothed, thr)
        return _alloc(nodes, _lagged(self, n_cur), eff)

    def forecast_diagnostics(self) -> dict:
        eff = np.asarray(self._eff_log, dtype=float)
        raw = np.asarray(self._raw_pred_log, dtype=float)
        ema = np.asarray(self._ema_pred_log, dtype=float)
        w = self.load_predictor.window_size
        T = len(eff)
        if T < w + 2:
            return {}
        idx = np.arange(w, T - 1)
        target = eff[idx + 1]
        ok = target > 0

        def mape(pred):
            return float(np.mean(np.abs(pred[ok] - target[ok]) / target[ok]) * 100.0)

        cums = np.cumsum(eff)
        runmean = cums[idx] / (idx + 1)
        movavg = np.array([eff[i - w + 1: i + 1].mean() for i in idx])
        return {
            "mape_lstm": mape(raw[idx]),
            "mape_smoothed": mape(ema[idx]),
            "mape_persistence": mape(eff[idx]),
            "mape_movavg": mape(movavg),
            "mape_runmean": mape(runmean),
        }


# ==============================================================================
# System 7: moving-average forecast + detector + the SAME PPO (isolates the LSTM)
# ==============================================================================
class MAForecastPPOPolicy(LoadBalancingPolicy):
    has_detector = True

    def __init__(self, threat_scorer, ppo_orchestrator, window: int = 10):
        self.threat_scorer = threat_scorer
        self.ppo_orchestrator = ppo_orchestrator
        self.window = int(window)
        self.rate_history = []
        self._pending_n = N_NODES
        _init_detector_state(self)

    def decide(self, nodes: list, offered_rate_pps: float, context: dict) -> dict:
        eff, thr = _admit(self, offered_rate_pps, context)
        self.rate_history.append(eff)
        if len(self.rate_history) > self.window:
            self.rate_history.pop(0)
        forecast = float(np.mean(self.rate_history))
        n_cur = self.ppo_orchestrator.n_active_for(forecast, thr)
        return _alloc(nodes, _lagged(self, n_cur), eff)


# ==============================================================================
# Reference policy: closed-form EDP-optimal n* (paper Eq. 5), brute force over n = 1..N
# ==============================================================================
class OracleNStarPolicy(LoadBalancingPolicy):
    """Reference policy: every interval choose the node count n in 1..N that
    minimises the interval EDP (energy of all N nodes x mean delay of the ACTIVE
    nodes) for the load it is given, split equally over n nodes; the other nodes
    sleep. This is the per-interval objective behind paper Eq. (5), solved by
    brute force. It uses no forecast and no detector."""

    def __init__(self, n_nodes: int = N_NODES, capacity: float = NODE_CAPACITY_PPS):
        self.n_nodes, self.capacity = n_nodes, capacity

    def _edp(self, load: float, n: int) -> float:
        per = load / n
        energy = 0.0
        delays = []
        for i in range(self.n_nodes):
            if i < n:
                energy += calculate_power(NodeState.ACTIVE, calculate_utilization(per, self.capacity))
                delays.append(calculate_delay(per, self.capacity))
            else:
                energy += calculate_power(NodeState.SLEEP, 0.0)
        return energy * (sum(delays) / len(delays))

    def n_star(self, load: float) -> int:
        if load <= 0:
            return 1
        return min(range(1, self.n_nodes + 1), key=lambda k: self._edp(load, k))

    def decide(self, nodes: list, offered_rate_pps: float, context: dict) -> dict:
        n = self.n_star(offered_rate_pps)
        ids = [node.node_id for node in nodes]
        return {"allocations": {nid: (offered_rate_pps / n if i < n else 0.0) for i, nid in enumerate(ids)},
                "sleep_node_ids": [nid for i, nid in enumerate(ids) if i >= n]}


# ==============================================================================
# System 6: detector + closed-form n* on the last admitted load (no learning at all)
# ==============================================================================
class AnalyticReactivePolicy(LoadBalancingPolicy):
    has_detector = True

    def __init__(self, threat_scorer=None):
        self.threat_scorer = threat_scorer
        self._oracle = OracleNStarPolicy()
        self._pending_n = N_NODES
        _init_detector_state(self)

    def decide(self, nodes: list, offered_rate_pps: float, context: dict) -> dict:
        eff, _ = _admit(self, offered_rate_pps, context)
        n_cur = self._oracle.n_star(eff)
        return _alloc(nodes, _lagged(self, n_cur), eff)


# ==============================================================================
# Policy factory
# ==============================================================================
def build_policy(system_name: str, models: dict) -> LoadBalancingPolicy:
    ts = models.get("threat_scorer")
    if system_name == "system1_round_robin":
        return RoundRobinPolicy()
    elif system_name == "system2_ml_only_xgboost":
        return MLOnlyPolicy(ts)
    elif system_name == "system3_rl_only_ppo":
        return RLOnlyPolicy(models["ppo_orchestrator"])
    elif system_name == "system4_xgboost_ppo":
        return XGBoostPPOPolicy(ts, models["ppo_orchestrator"])
    elif system_name == "system4b_xgboost_ppo_blind":
        return XGBoostPPOPolicy(ts, models["ppo_blind"])
    elif system_name == "system5_lstm_xgboost_ppo":
        return LSTMXGBoostPPOPolicy(ts, models["ppo_orchestrator"], models["load_predictor"])
    elif system_name == "system6_analytic_reactive":
        return AnalyticReactivePolicy(ts)
    elif system_name == "system7_ma_forecast_ppo":
        return MAForecastPPOPolicy(ts, models["ppo_orchestrator"])
    else:
        raise ValueError(f"Unknown system_name: {system_name}")


RESULT_EXTRA_FIELDS = [
    # legacy-convention companions
    "delay_pw_sec", "edp_pw", "delay_active_sec", "edp_active", "mean_active_nodes",
    # ground-truth security / availability metrics
    "benign_goodput", "benign_block_rate", "attack_pass_rate", "attack_delivered_fraction",
    "mean_admitted_fraction",
    "tp", "fp", "fn", "tn",
    # configuration echoes
    "block_fraction", "block_mode", "traffic_mode",
    # same-load reference oracle (EDP-optimal n* on the load the system admitted)
    "oracle_energy_joules", "oracle_edp", "oracle_edp_active",
    # system-5 forecast diagnostics
    "mape_lstm", "mape_smoothed", "mape_persistence", "mape_movavg", "mape_runmean",
    # ---- v8 ----
    "cfg", "control_lag", "flow_tau", "evasion_rho", "wake_energy_j", "conf_level",
    "benign_pkts_delivered", "energy_per_benign_kpkt_j", "edp_pw_per_goodput",
    "mean_flagged_share", "n_wake_events",
    "active_share_1", "active_share_2", "active_share_3", "active_share_4", "active_share_5",
]


def run_experiment(
    system_name: str,
    models: dict,
    num_devices: int,
    packet_size_bytes: int,
    bandwidth_mbps: float,
    scenario: str,
    seed: int,
    num_intervals: int = NUM_INTERVALS_PER_RUN,
    traffic_mode: str = "iid",
    block_fraction: float = None,
    block_threshold: float = None,
    block_mode: str = None,
    flow_tau: float = None,
    evasion_rho: float = None,
    control_lag: int = None,
    wake_energy_j: float = None,
    flow_drop: float = None,
    interval_threat_obs: str = None,
) -> dict:
    """Run ONE (system, scale, scenario, seed) experiment. See the change log for the v8 knobs.
    `mean_attack_pass_rate` keeps its v6 definition (mean admitted fraction of ALL traffic)."""
    global THREAT_BLOCK_FRACTION, THREAT_BLOCK_THRESHOLD, BLOCK_MODE
    global FLOW_TAU, FLOW_DROP, EVASION_RHO, CONTROL_LAG, WAKE_ENERGY_J, INTERVAL_THREAT_OBS
    saved = (THREAT_BLOCK_FRACTION, THREAT_BLOCK_THRESHOLD, BLOCK_MODE,
             FLOW_TAU, FLOW_DROP, EVASION_RHO, CONTROL_LAG, WAKE_ENERGY_J, INTERVAL_THREAT_OBS)
    if block_fraction is not None:
        THREAT_BLOCK_FRACTION = float(block_fraction)
    if block_threshold is not None:
        THREAT_BLOCK_THRESHOLD = float(block_threshold)
    if block_mode is not None:
        BLOCK_MODE = str(block_mode)
    if flow_tau is not None:
        FLOW_TAU = float(flow_tau)
    if flow_drop is not None:
        FLOW_DROP = float(flow_drop)
    if evasion_rho is not None:
        EVASION_RHO = float(evasion_rho)
    if control_lag is not None:
        CONTROL_LAG = int(control_lag)
    if wake_energy_j is not None:
        WAKE_ENERGY_J = float(wake_energy_j)
    if interval_threat_obs is not None:
        INTERVAL_THREAT_OBS = str(interval_threat_obs)
    try:
        return _run_experiment_impl(system_name, models, num_devices, packet_size_bytes,
                                    bandwidth_mbps, scenario, seed, num_intervals, traffic_mode)
    finally:
        (THREAT_BLOCK_FRACTION, THREAT_BLOCK_THRESHOLD, BLOCK_MODE,
         FLOW_TAU, FLOW_DROP, EVASION_RHO, CONTROL_LAG, WAKE_ENERGY_J, INTERVAL_THREAT_OBS) = saved


def _run_experiment_impl(system_name, models, num_devices, packet_size_bytes, bandwidth_mbps,
                         scenario, seed, num_intervals, traffic_mode) -> dict:
    nodes = [FogNode(node_id=i, capacity_pps=NODE_CAPACITY_PPS) for i in range(N_NODES)]
    policy = build_policy(system_name, models)
    controller = SDNController(nodes, policy, interval_duration_sec=INTERVAL_DURATION_SEC)

    traffic_gen = make_traffic_generator(seed, traffic_mode, num_intervals)   # v9: iid | temporal (synthetic AR) | real
    is_attack_label = (scenario == "ddos")
    has_detector = bool(getattr(policy, "has_detector", False))
    flow_mode = (BLOCK_MODE == "flow")
    pool = models.get("flow_pool") if flow_mode else None
    if flow_mode and has_detector and pool is None:
        raise RuntimeError("BLOCK_MODE='flow' needs models['flow_pool'] (flow_pool.FlowPool)")
    # separate stream for the detector's flow draws: identical for every system of the same (seed, scale, scenario)
    feat_rng = np.random.default_rng([int(seed), 7919, int(num_devices), {"normal": 0, "critical_health": 1, "ddos": 2}[scenario]])

    oracle_ctrl = SDNController([FogNode(node_id=i, capacity_pps=NODE_CAPACITY_PPS) for i in range(N_NODES)],
                                OracleNStarPolicy(), interval_duration_sec=INTERVAL_DURATION_SEC)
    oracle_active_delay_sum = 0.0

    pass_rates = []
    total_overloaded_intervals = 0
    benign_offered = attack_offered = 0.0
    benign_blocked = attack_blocked = 0.0
    benign_delivered = attack_delivered = 0.0
    pw_num = pw_den = 0.0
    active_delay_sum = 0.0
    active_nodes_sum = 0.0
    active_hist = np.zeros(N_NODES + 1)
    tp = fp = fn = tn = 0
    wake_events = 0
    prev_active = None

    for _ in range(num_intervals):
        interval_traffic = traffic_gen.generate_interval(
            num_devices=num_devices, packet_size_bytes=packet_size_bytes,
            bandwidth_mbps=bandwidth_mbps, scenario=scenario, with_flows=(flow_mode and has_detector),
        )
        bn = interval_traffic["benign_rate_pps"]
        at = interval_traffic["attack_rate_pps"]
        ctx = {"byte_rate_bps": interval_traffic["byte_rate_bps"], "scenario": scenario,
               "bandwidth_mbps": bandwidth_mbps, "packet_size_bytes": packet_size_bytes,
               "num_devices": num_devices,
               "benign_rate_pps": bn, "attack_rate_pps": at}
        if flow_mode and has_detector:
            fr, fl = interval_traffic["flow_rate"], interval_traffic["flow_label"]
            ctx["flow_rate"] = fr
            ctx["flow_label"] = fl
            ctx["flow_score"] = pool.score_flows(fr, fl, feat_rng, EVASION_RHO)
        result = controller.step(offered_rate_pps=interval_traffic["packet_rate_pps"], context=ctx)
        pass_rates.append(getattr(policy, "last_pass_rate", 1.0))
        if result["n_overloaded"] > 0:
            total_overloaded_intervals += 1

        pb = getattr(policy, "last_pass_benign", 1.0)
        pa = getattr(policy, "last_pass_attack", 1.0)
        alloc = result["allocations"]
        tot = sum(alloc.values())
        served = sum(min(v, NODE_CAPACITY_PPS) for v in alloc.values())
        served_frac = (served / tot) if tot > 0 else 1.0

        benign_offered += bn
        attack_offered += at
        benign_blocked += bn * (1.0 - pb)
        attack_blocked += at * (1.0 - pa)
        benign_delivered += bn * pb * served_frac
        attack_delivered += at * pa * served_frac

        o_res = oracle_ctrl.step(offered_rate_pps=tot)
        oracle_active_delay_sum += o_res["mean_delay_sec"]

        node_delay = {r["node_id"]: r["delay_sec"] for r in result["per_node"]}
        pw_num += sum(alloc[nid] * node_delay[nid] for nid in alloc)
        pw_den += tot
        active_delay_sum += result["mean_delay_sec"]
        active_nodes_sum += result["n_active_nodes"]
        active_hist[int(min(max(result["n_active_nodes"], 0), N_NODES))] += 1
        if prev_active is not None and result["n_active_nodes"] > prev_active:
            wake_events += result["n_active_nodes"] - prev_active
        prev_active = result["n_active_nodes"]

        if has_detector and not flow_mode:
            flagged = bool(getattr(policy, "last_flagged", False))
            if is_attack_label and flagged:
                tp += 1
            elif is_attack_label and not flagged:
                fn += 1
            elif (not is_attack_label) and flagged:
                fp += 1
            else:
                tn += 1

    if has_detector and flow_mode:
        tp, fp, fn, tn = (policy.conf[k] for k in ("tp", "fp", "fn", "tn"))

    stats = controller.cumulative_stats()
    energy = stats["total_energy_joules"] + WAKE_ENERGY_J * wake_events
    mean_delay_legacy = stats["mean_delay_sec"]
    edp_legacy = energy * mean_delay_legacy
    delay_pw = (pw_num / pw_den) if pw_den > 0 else 0.0
    delay_active = active_delay_sum / num_intervals
    o_stats = oracle_ctrl.cumulative_stats()

    nan = float("nan")
    diag = policy.forecast_diagnostics() if hasattr(policy, "forecast_diagnostics") else {}
    goodput = (benign_delivered / benign_offered) if benign_offered > 0 else nan
    edp_pw = energy * delay_pw
    n_calls = max(getattr(policy, "n_admit_calls", 0), 1)

    return {
        "system": system_name,
        "num_devices": num_devices,
        "packet_size_bytes": packet_size_bytes,
        "bandwidth_mbps": bandwidth_mbps,
        "scenario": scenario,
        "seed": seed,
        "energy_joules": energy,
        "delay_sec": mean_delay_legacy,
        "edp": edp_legacy,
        "mean_attack_pass_rate": float(np.mean(pass_rates)),
        "overloaded_fraction": total_overloaded_intervals / num_intervals,
        "delay_pw_sec": delay_pw,
        "edp_pw": edp_pw,
        "delay_active_sec": delay_active,
        "edp_active": energy * delay_active,
        "mean_active_nodes": active_nodes_sum / num_intervals,
        "benign_goodput": goodput,
        "benign_block_rate": (benign_blocked / benign_offered) if benign_offered > 0 else nan,
        "attack_pass_rate": ((attack_offered - attack_blocked) / attack_offered) if attack_offered > 0 else nan,
        "attack_delivered_fraction": (attack_delivered / attack_offered) if attack_offered > 0 else nan,
        "mean_admitted_fraction": float(np.mean(pass_rates)),
        "tp": tp if has_detector else None,
        "fp": fp if has_detector else None,
        "fn": fn if has_detector else None,
        "tn": tn if has_detector else None,
        "block_fraction": (FLOW_DROP if flow_mode else THREAT_BLOCK_FRACTION) if has_detector else 0.0,
        "block_mode": BLOCK_MODE if has_detector else "none",
        "traffic_mode": traffic_mode,
        "oracle_energy_joules": o_stats["total_energy_joules"],
        "oracle_edp": o_stats["edp"],
        "oracle_edp_active": o_stats["total_energy_joules"] * oracle_active_delay_sum / num_intervals,
        "mape_lstm": diag.get("mape_lstm", nan),
        "mape_smoothed": diag.get("mape_smoothed", nan),
        "mape_persistence": diag.get("mape_persistence", nan),
        "mape_movavg": diag.get("mape_movavg", nan),
        "mape_runmean": diag.get("mape_runmean", nan),
        "cfg": cfg_tag(),
        "control_lag": int(CONTROL_LAG),
        "flow_tau": FLOW_TAU,
        "evasion_rho": EVASION_RHO,
        "wake_energy_j": WAKE_ENERGY_J,
        "conf_level": ("flow" if flow_mode else "interval") if has_detector else "none",
        "benign_pkts_delivered": benign_delivered * INTERVAL_DURATION_SEC,
        "energy_per_benign_kpkt_j": (energy / (benign_delivered * INTERVAL_DURATION_SEC / 1000.0))
                                     if benign_delivered > 0 else nan,
        "edp_pw_per_goodput": (edp_pw / goodput) if (goodput == goodput and goodput > 0) else nan,
        "mean_flagged_share": (policy.flagged_share_sum / n_calls) if has_detector else nan,
        "n_wake_events": wake_events,
        **{f"active_share_{k}": float(active_hist[k] / num_intervals) for k in range(1, N_NODES + 1)},
    }


if __name__ == "__main__":
    from train_models import train_all

    models = train_all(force=False)
    for system_name in ALL_SYSTEM_NAMES:
        row = run_experiment(system_name=system_name, models=models, num_devices=100,
                             packet_size_bytes=512, bandwidth_mbps=1000, scenario="ddos", seed=1,
                             num_intervals=50)
        print(f"[Smoke Test] {system_name:30s} energy={row['energy_joules']:9.1f} J  "
              f"edp_pw={row['edp_pw']:9.3f}  goodput={row['benign_goodput']:.3f}  "
              f"atk_pass={row['attack_pass_rate']:.3f}")
