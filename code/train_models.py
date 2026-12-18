import sys
sys.path.insert(0, '.')

import os
import numpy as np

from xgboost_threat_scorer import ThreatScorer
from ppo_orchestrator import PPOOrchestrator
from lstm_predictor import LoadPredictor
from traffic_generator import TrafficGenerator, SCENARIOS, make_traffic_generator
import real_series
from flow_pool import FlowPool

# ==============================================================================
# v8 CHANGE LOG (train_models.py)
#  * Models live in models/v8 (v6/v7 models are never touched).
#  * NEW flow-level detector: FlowPool built from the raw CICIDS2017 flows (benign: Monday + same-day benign of
#    the Friday-DDoS capture; attack: the Friday-DDoS flows), block-wise train/test split, XGBoost on the
#    train blocks, scores of the TEST blocks stored for rate-matched replay (flow_pool.py).
#  * NEW PPO: trained on simulator TRANSITIONS (ppo_orchestrator.FogTransitionEnv): obs = last admitted load +
#    flagged share, reward = -log10 EDP on the realised next admitted load. Two agents with the same seed and
#    data: "aware" (sees the flagged share) and "blind" (threat input masked).
#  * NEW LSTM: trained on ADMITTED-load series produced by the same pipeline (flow detector in the loop),
#    one model for i.i.d. and one for temporal traffic.
#  * The v7 interval-level ThreatScorer is still trained (comparator for BLOCK_MODE "uniform"/"oracle_selective").
#  * Training seeds are >= 20,000; evaluation seeds never overlap (V8_PREREG.md).
# ==============================================================================

MODELS_DIR = "/content/drive/MyDrive/SDN_Fog_Thesis/models/v9"
RAW_CICIDS_DIR = "/content/drive/MyDrive/SDN_Fog_Thesis/data/raw_cicids2017"
RAW_TS_DIR = "/content/drive/MyDrive/SDN_Fog_Thesis/data/raw_cicids2017_ts"   # v9: GeneratedLabelledFlows (with Timestamp)
BENIGN_FILES = ["Monday-WorkingHours.pcap_ISCX.csv"]
ATTACK_FILE = "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"

N_NODES = 5
NODE_CAPACITY_PPS = 20000
TRAIN_SEED = 20001                       # PPO / XGBoost / LSTM seed (>= 20,000: disjoint from every evaluation seed)
SERIES_SEED0 = 20100                     # first traffic seed used to generate training series
FIXED_BANDWIDTH_MBPS = 1000
FIXED_PACKET_SIZE_BYTES = 512

# training budget (the notebook's configuration cell overrides this through set_train_cfg)
TRAIN_CFG = dict(ppo_steps=150_000, series_seeds=10, lstm_seeds=3, lstm_epochs=20,
                 intervals=900, flow_backend=os.environ.get("SDNFOG_FLOW_BACKEND", "cicids"),
                 flow_max_per_class=250_000, tau=0.5, evasion_rho=0.0, flow_drop=1.0,
                 use_real=True, real_series_seeds=30)


def set_train_cfg(**kw):
    for k, v in kw.items():
        if k not in TRAIN_CFG:
            raise KeyError(k)
        TRAIN_CFG[k] = v
    return dict(TRAIN_CFG)


# ------------------------------------------------------------------------------
# v7 interval-level ThreatScorer (comparator only)
# ------------------------------------------------------------------------------
def train_and_save_threat_scorer(force: bool = False) -> ThreatScorer:
    path = os.path.join(MODELS_DIR, "xgboost_threat_scorer.json")
    scorer = ThreatScorer()
    if os.path.exists(path) and not force:
        print(f"[Train] interval-level ThreatScorer exists at {path} — loading.")
        scorer.load(path)
        return scorer
    print("[Train] Training the v7 interval-level ThreatScorer (comparator for the uniform-block baseline)...")
    diagnostics = scorer.train(seed=TRAIN_SEED, device_scales=(50, 100, 200, 400),
                               bandwidth_values_mbps=(100, 500, 1000),
                               packet_size_bytes=FIXED_PACKET_SIZE_BYTES, n_samples_per_scenario=500)
    print(f"[Train] ThreatScorer diagnostics: {diagnostics}")
    scorer.save(path)
    return scorer


# ------------------------------------------------------------------------------
# v8 flow-level detector
# ------------------------------------------------------------------------------
def train_and_save_flow_pool(force: bool = False) -> FlowPool:
    d = os.path.join(MODELS_DIR, "flow_pool")
    if os.path.exists(os.path.join(d, "flow_pool_arrays.npz")) and not force:
        print(f"[Train] FlowPool exists at {d} — loading.")
        return FlowPool.load(d)
    backend = TRAIN_CFG["flow_backend"]
    if backend == "cicids":
        print(f"[Train] Building the flow pool from raw CICIDS2017 in {RAW_CICIDS_DIR} ...")
        pool = FlowPool.from_cicids(RAW_CICIDS_DIR, BENIGN_FILES, ATTACK_FILE,
                                    max_per_class=TRAIN_CFG["flow_max_per_class"], seed=TRAIN_SEED)
    elif backend == "synthetic":
        if os.environ.get("SDNFOG_ALLOW_SYNTHETIC") != "1":
            raise RuntimeError("flow_backend='synthetic' is a TEST STAND-IN; set SDNFOG_ALLOW_SYNTHETIC=1 to use it "
                               "(never for reported results).")
        print("[Train] !!! SYNTHETIC flow pool (tests only) !!!")
        pool = FlowPool.synthetic(n_per_class=20000, seed=TRAIN_SEED)
    else:
        raise ValueError(backend)
    print("[Train] Flow detector, offline flow-level test metrics:", pool.offline_report())
    pool.save(d)
    return pool


# ------------------------------------------------------------------------------
# training series / transitions
# ------------------------------------------------------------------------------
def simulate_admitted_series(pool, scales=(50, 100, 200, 400), scenarios=SCENARIOS, seeds=None,
                             n_intervals=None, traffic_mode="iid", tau=None, rho=None, drop=None,
                             bandwidth_mbps=FIXED_BANDWIDTH_MBPS, packet_size=FIXED_PACKET_SIZE_BYTES):
    """Dry-run of the detector-in-the-loop admission (no nodes): one dict per (scale, scenario, seed) with the
    ADMITTED load and the flagged share per interval. Same flow draws as experiment_runner (same rng layout)."""
    tau = TRAIN_CFG["tau"] if tau is None else tau
    rho = TRAIN_CFG["evasion_rho"] if rho is None else rho
    drop = TRAIN_CFG["flow_drop"] if drop is None else drop
    n_intervals = TRAIN_CFG["intervals"] if n_intervals is None else n_intervals
    seeds = list(range(SERIES_SEED0, SERIES_SEED0 + TRAIN_CFG["series_seeds"])) if seeds is None else list(seeds)
    sc_idx = {"normal": 0, "critical_health": 1, "ddos": 2}
    out = []
    if traffic_mode == "real":
        n_intervals = real_series.real_run_length()          # a real run is one real window (bank.n_real intervals)
    for nd in scales:
        for sc in scenarios:
            for sd in seeds:
                gen = make_traffic_generator(sd, traffic_mode, n_intervals)
                rng = np.random.default_rng([int(sd), 7919, int(nd), sc_idx[sc]])
                L = np.empty(n_intervals); thr = np.empty(n_intervals)
                for t in range(n_intervals):
                    it = gen.generate_interval(nd, packet_size, bandwidth_mbps, sc, with_flows=True)
                    fr, fl = it["flow_rate"], it["flow_label"]
                    off = it["packet_rate_pps"]
                    flagged = pool.score_flows(fr, fl, rng, rho) > tau
                    if flagged.any():
                        L[t] = float((fr * (1.0 - drop * flagged)).sum())
                        thr[t] = float(fr[flagged].sum() / off) if off > 0 else 0.0
                    else:
                        L[t] = off
                        thr[t] = 0.0
                out.append({"scale": nd, "scenario": sc, "seed": sd, "mode": traffic_mode,
                            "admitted": L, "threat": thr})
    return out


def build_transitions(series_list) -> dict:
    a, b, c = [], [], []
    for s in series_list:
        a.append(s["admitted"][:-1]); b.append(s["threat"][:-1]); c.append(s["admitted"][1:])
    return {"obs_load": np.concatenate(a), "obs_threat": np.concatenate(b), "next_load": np.concatenate(c)}


def _transitions_path():
    return os.path.join(MODELS_DIR, "ppo_transitions.npz")


def get_transitions(pool, force: bool = False) -> dict:
    p = _transitions_path()
    if os.path.exists(p) and not force:
        z = np.load(p)
        return {k: z[k] for k in z.files}
    print("[Train] Simulating admitted-load transitions for PPO training (iid + temporal, flow detector in the loop)...")
    series = (simulate_admitted_series(pool, traffic_mode="iid")
              + simulate_admitted_series(pool, traffic_mode="temporal"))
    if TRAIN_CFG["use_real"]:           # v9: also the REAL train-day windows (Mon-Wed), seeds >= 20,000
        series += simulate_admitted_series(pool, traffic_mode="real",
                                           seeds=range(SERIES_SEED0, SERIES_SEED0 + TRAIN_CFG["real_series_seeds"]))
    tr = build_transitions(series)
    os.makedirs(MODELS_DIR, exist_ok=True)
    np.savez_compressed(p, **tr)
    print(f"[Train] {len(tr['obs_load']):,} transitions saved to {p}")
    return tr


def train_and_save_ppo_transition(pool, force: bool = False, mask_threat: bool = False, seed: int = None,
                                  total_timesteps: int = None, tag: str = "") -> PPOOrchestrator:
    seed = TRAIN_SEED if seed is None else seed
    total_timesteps = TRAIN_CFG["ppo_steps"] if total_timesteps is None else total_timesteps
    name = ("ppo_transition_blind" if mask_threat else "ppo_transition_aware") + tag
    path = os.path.join(MODELS_DIR, name)
    tr = get_transitions(pool)
    orch = PPOOrchestrator(n_nodes=N_NODES, capacity_pps=NODE_CAPACITY_PPS, seed=seed, reward_version="v2",
                           env_kind="transition", transitions=tr, mask_threat=mask_threat)
    if os.path.exists(path + ".zip") and not force:
        print(f"[Train] {name} exists — loading.")
        orch.load(path)
        return orch
    print(f"[Train] Training PPO ({'BLIND' if mask_threat else 'AWARE'}), {total_timesteps:,} steps, seed {seed} ...")
    orch.train(total_timesteps=total_timesteps, verbose=0)
    orch.save(path)
    return orch


def train_and_save_load_predictor(pool, force: bool = False, traffic_mode: str = "iid") -> LoadPredictor:
    name = {"temporal": "lstm_predictor_temporal.keras", "real": "lstm_predictor_real.keras"}.get(traffic_mode, "lstm_predictor.keras")
    path = os.path.join(MODELS_DIR, name)
    predictor = LoadPredictor(window_size=10)
    if os.path.exists(path) and not force:
        print(f"[Train] LoadPredictor ({traffic_mode}) exists — loading.")
        predictor.load(path)
        return predictor
    print(f"[Train] LSTM on ADMITTED-load series ({traffic_mode} traffic, flow detector in the loop)...")
    n_seed = TRAIN_CFG["real_series_seeds"] if traffic_mode == "real" else TRAIN_CFG["lstm_seeds"]
    seeds = range(SERIES_SEED0 + 500, SERIES_SEED0 + 500 + n_seed)
    series = simulate_admitted_series(pool, seeds=seeds, traffic_mode=traffic_mode)
    rates = np.concatenate([s["admitted"] for s in series])      # run boundaries create <1 % junk windows
    diagnostics = predictor.train(list(rates), epochs=TRAIN_CFG["lstm_epochs"], verbose=0)
    print(f"[Train] LoadPredictor ({traffic_mode}) diagnostics: {diagnostics}")
    os.makedirs(MODELS_DIR, exist_ok=True)
    predictor.save(path)
    return predictor


def train_all(force: bool = False) -> dict:
    """Train (or load) every component. Keys: threat_scorer (v7 interval-level), flow_pool (v8 detector),
    ppo_orchestrator (aware), ppo_blind, load_predictor (iid), load_predictor_temporal."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    threat_scorer = train_and_save_threat_scorer(force=force)
    pool = train_and_save_flow_pool(force=force)
    ppo = train_and_save_ppo_transition(pool, force=force, mask_threat=False)
    ppo_blind = train_and_save_ppo_transition(pool, force=force, mask_threat=True)
    lp = train_and_save_load_predictor(pool, force=force, traffic_mode="iid")
    lp_t = train_and_save_load_predictor(pool, force=force, traffic_mode="temporal")
    lp_r = train_and_save_load_predictor(pool, force=force, traffic_mode="real") if TRAIN_CFG["use_real"] else None
    print("\n" + "=" * 60 + "\nALL v9 MODELS READY\n" + "=" * 60)
    out = {"threat_scorer": threat_scorer, "flow_pool": pool, "ppo_orchestrator": ppo, "ppo_blind": ppo_blind,
            "load_predictor": lp, "load_predictor_temporal": lp_t}
    if lp_r is not None:
        out["load_predictor_real"] = lp_r
    return out


def models_for(models: dict, traffic_mode: str) -> dict:
    """Copy of `models` whose `load_predictor` matches the traffic mode (System 5 uses the matching LSTM)."""
    m = dict(models)
    if traffic_mode == "temporal" and "load_predictor_temporal" in models:
        m["load_predictor"] = models["load_predictor_temporal"]
    if traffic_mode == "real" and "load_predictor_real" in models:
        m["load_predictor"] = models["load_predictor_real"]
    return m


if __name__ == "__main__":
    train_all()
