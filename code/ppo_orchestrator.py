import gymnasium as gym
from gymnasium import spaces
import numpy as np
import stable_baselines3 as sb3
import os

from fog_node import FogNode
from energy_delay_model import (
    NodeState,
    calculate_utilization,
    calculate_power,
    calculate_delay,
)

# ==============================================================================
# v7 CHANGE LOG (ppo_orchestrator.py)
# ------------------------------------------------------------------------------
#  1. BUG FIX — non-reproducible training environment.
#     v6's FogOrchestrationEnv.reset() did `self.rng = np.random.default_rng(seed)`
#     on EVERY reset. Stable-Baselines3 passes seed=None on every reset except the
#     first, and default_rng(None) draws fresh OS entropy, so the training
#     distribution of (load, threat) was NOT controlled by the PPO seed: two runs
#     with the same seed trained on different data. The env now draws from
#     Gymnasium's own seeded generator (self.np_random), which persists across
#     resets, so `PPOOrchestrator(seed=s)` is reproducible.
#  2. `reward_version`: "v1" (default) is EXACTLY the v6 reward, so v6 numbers
#     keep their meaning. "v2" is an EDP-aware reward:  r = -log10(E(n) * d(n)),
#     i.e. the agent is rewarded for the same objective (energy x delay) that the
#     paper's closed-form optimum (Eq. 5) and the headline EDP metric use.
#     (v1 rewards the cheapest *stable* configuration, which is
#     n = floor(L/C)+1 and is NOT the EDP-optimal n* — they are different
#     optimisation targets.)
#  3. Pure helper functions reward_value() / optimal_action() are exported so the
#     analysis cells use ONE definition of the reward, instead of re-implementing
#     it in every cell.
#  4. PPO_HYPERPARAMS is a module-level dict (v6 values, unchanged) so the
#     convergence / multi-seed / sensitivity analyses train with exactly the same
#     settings as the production agent.
#  5. PPOOrchestrator.n_active_for() — fast action lookup used by the analyses.
#
#  v7 DESIGN LIMITATION (the reason v8 exists): the threat score is part of the
#  observation but is sampled independently of everything and never enters the
#  reward, so a trained agent has no incentive to use it ("bandit" env, kept).
#
# v8 CHANGE LOG
#  * New env kind "transition" (FogTransitionEnv): an episode is one real simulator transition
#    (observation at the end of interval t = last ADMITTED load and the flagged share of the
#    offered load; reward = -log10(E(n) * d(n)) evaluated on the REALISED admitted load of
#    interval t+1). The threat observation is therefore informative about the next load
#    (attacks make the next admitted load more volatile) and the agent can use it if that helps.
#  * mask_threat=True trains/uses the same env with the threat input forced to 0 (the "blind"
#    twin used for the security-awareness ablation, H2 in V8_PREREG.md).
#  * reward/optimum helpers and the "bandit" env are unchanged, so v7 analyses still run.
# ==============================================================================

# Reward weights (hyperparameters tuned for thesis)
ENERGY_WEIGHT = 2.0
DELAY_WEIGHT = 5.0
OVERLOAD_PENALTY = 8.0 # Tuned to heavily penalize overload

# Observation space bounds (normalized to [0,1])
MAX_OFFERED_RATE_FRACTION = 1.5 # Max offered rate relative to total capacity
MAX_THREAT_SCORE = 1.0 # Max probability
MAX_CAPACITY_RATIO = 1.0 # Max capacity ratio

# Production PPO hyper-parameters (v6 values; shared with every analysis cell).
PPO_HYPERPARAMS = dict(n_steps=256, batch_size=64, ent_coef=0.02, learning_rate=3e-4)

REWARD_VERSIONS = ("v1", "v2")


# ==============================================================================
# Pure reward / optimum helpers (single source of truth)
# ==============================================================================
def reward_value(offered_rate: float, n_active: int, version: str = "v1",
                 n_nodes: int = 5, capacity_pps: float = 20000.0) -> float:
    """Reward of activating `n_active` (1..n_nodes) nodes under `offered_rate` pps,
    EQUAL split across the active nodes. v1 reproduces FogOrchestrationEnv exactly."""
    n_active = int(n_active)
    per = offered_rate / n_active
    util = calculate_utilization(per, capacity_pps)
    energy = (n_active * calculate_power(NodeState.ACTIVE, util)
              + (n_nodes - n_active) * calculate_power(NodeState.SLEEP, 0.0))
    delay = calculate_delay(per, capacity_pps)           # M/M/1, or the 1 s penalty
    if version == "v1":
        norm_e = energy / (n_nodes * 15.0)
        norm_d = min(1.0, delay)
        over = 1.0 if per >= capacity_pps else 0.0
        return -(ENERGY_WEIGHT * norm_e + DELAY_WEIGHT * norm_d + OVERLOAD_PENALTY * over)
    elif version == "v2":
        return -float(np.log10(max(energy * delay, 1e-12)))
    raise ValueError(f"reward_version must be one of {REWARD_VERSIONS}, got {version!r}")


def optimal_action(offered_rate: float, version: str = "v1", n_nodes: int = 5,
                   capacity_pps: float = 20000.0) -> int:
    """Brute-force optimum number of active nodes (1..n_nodes) for the given reward."""
    return max(range(1, n_nodes + 1),
               key=lambda n: reward_value(offered_rate, n, version, n_nodes, capacity_pps))


class FogOrchestrationEnv(gym.Env):
    """
    Custom Gymnasium Environment for PPO-based fog node orchestration.

    State:
        [normalized_offered_rate, normalized_threat_score, normalized_capacity_ratio]
        - normalized_offered_rate: current offered rate (pps) / total_fleet_capacity (pps)
        - normalized_threat_score: XGBoost threat probability [0, 1]
        - normalized_capacity_ratio: N_nodes needed to handle offered_rate without overload / N_nodes total

    Action:
        Discrete(n_nodes): action k (0-indexed) means "activate the first k+1 nodes"
                           (by node_id order), sleep the rest.

    Reward (reward_version="v1", the v6 reward):
        reward = -(ENERGY_WEIGHT * normalized_energy + DELAY_WEIGHT * normalized_delay
                   + OVERLOAD_PENALTY * overloaded_fraction)
    Reward (reward_version="v2"):  reward = -log10(E * d)   (EDP-aware)

    Every episode is a SINGLE step (contextual bandit): the load is drawn
    uniformly in [5%, 130%] of fleet capacity, the threat score uniformly in [0,1].
    """

    def __init__(self, n_nodes: int, capacity_pps: float, seed: int = 0,
                 reward_version: str = "v1"):
        super().__init__()
        if reward_version not in REWARD_VERSIONS:
            raise ValueError(f"reward_version must be one of {REWARD_VERSIONS}")
        self.reward_version = reward_version
        self.n_nodes = n_nodes
        self.capacity_pps = capacity_pps
        self.total_capacity_pps = n_nodes * capacity_pps
        self.rng = np.random.default_rng(seed)

        # Observation space
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([MAX_OFFERED_RATE_FRACTION, MAX_THREAT_SCORE, MAX_CAPACITY_RATIO],
                          dtype=np.float32),
            dtype=np.float32,
        )

        # Action space: Discrete(n_nodes) means select 0 to n_nodes-1 nodes to be active
        self.action_space = spaces.Discrete(n_nodes)

        # Environment state (resets per episode)
        self.current_offered_rate = 0.0
        self.current_threat_score = 0.0

        # Create dummy nodes for reward calculation
        self._temp_nodes = [FogNode(i, capacity_pps) for i in range(n_nodes)]

    def _get_obs(self, offered_rate, threat_score):
        # Calculate needed_nodes_ratio
        if offered_rate <= 0:
            needed_nodes = 0
        else:
            needed_nodes = np.ceil(offered_rate / self.capacity_pps)
        capacity_ratio = min(1.0, needed_nodes / self.n_nodes)

        return np.array([
            offered_rate / self.total_capacity_pps,
            threat_score,
            capacity_ratio,
        ], dtype=np.float32)

    def _get_reward(self, offered_rate: float, threat_score: float, n_active_nodes: int):
        if self.reward_version == "v2":
            return reward_value(offered_rate, max(1, n_active_nodes), "v2",
                                self.n_nodes, self.capacity_pps)

        # ---- v1 (v6 reward, unchanged) -----------------------------------
        # Reset temp nodes for accurate calculation
        for node in self._temp_nodes:
            node.reset_stats() # This also sets nodes to ACTIVE

        # Simulate load distribution for reward calculation
        if n_active_nodes == 0:
            # If no nodes are active, all traffic is dropped, resulting in high delay/energy penalty
            total_energy = self.n_nodes * calculate_power(NodeState.SLEEP, 0.0) # all nodes sleep
            mean_delay = calculate_delay(offered_rate, 0) # infinite delay
            overloaded_fraction = 1.0 # all traffic is effectively overloaded
        else:
            per_node_rate = offered_rate / n_active_nodes
            total_energy = 0.0
            delays = []
            n_overloaded = 0

            for i in range(self.n_nodes):
                if i < n_active_nodes:
                    # Active node
                    utilization = calculate_utilization(per_node_rate, self.capacity_pps)
                    total_energy += calculate_power(NodeState.ACTIVE, utilization)
                    delays.append(calculate_delay(per_node_rate, self.capacity_pps))
                    if per_node_rate >= self.capacity_pps:
                        n_overloaded += 1
                else:
                    # Sleeping node
                    total_energy += calculate_power(NodeState.SLEEP, 0.0)

            mean_delay = sum(delays) / len(delays) if delays else 0.0
            overloaded_fraction = n_overloaded / n_active_nodes

        # Normalize metrics for reward function
        # Max possible energy is n_nodes * P_MAX_WATTS
        normalized_energy = total_energy / (self.n_nodes * 15.0) # 15.0 is P_MAX_WATTS
        normalized_delay = min(1.0, mean_delay) # Cap delay at 1.0 for stability

        reward = -(ENERGY_WEIGHT * normalized_energy + DELAY_WEIGHT * normalized_delay
                   + OVERLOAD_PENALTY * overloaded_fraction)

        return reward

    def _draw_state(self):
        # v7 FIX: draw from Gymnasium's seeded generator (persists across resets).
        rng = self.np_random
        self.current_offered_rate = float(rng.uniform(0.05 * self.total_capacity_pps,
                                                       1.3 * self.total_capacity_pps))
        self.current_threat_score = float(rng.uniform(0.0, 1.0))

    def step(self, action):
        n_active_nodes = int(action) + 1  # action 0 means 1 node active, etc.

        reward = self._get_reward(self.current_offered_rate, self.current_threat_score, n_active_nodes)

        # Single-step episodes (contextual bandit): the returned observation is
        # a terminal observation that Stable-Baselines3 discards; the next
        # episode's state is drawn in reset().
        self._draw_state()
        observation = self._get_obs(self.current_offered_rate, self.current_threat_score)

        terminated = True
        truncated = False
        info = {}

        return observation, reward, terminated, truncated, info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)  # seeds self.np_random when seed is not None
        self._draw_state()
        observation = self._get_obs(self.current_offered_rate, self.current_threat_score)
        info = {}
        return observation, info


class FogTransitionEnv(gym.Env):
    """v8 training env built from simulator transitions (see header). `transitions` is a dict of
    equal-length arrays: obs_load (pps, admitted at t), obs_threat (flagged share at t, in [0,1]),
    next_load (pps, admitted at t+1). One step = one transition (contextual bandit with a
    realised, not the observed, load in the reward)."""

    def __init__(self, n_nodes: int, capacity_pps: float, transitions: dict, seed: int = 0,
                 mask_threat: bool = False):
        super().__init__()
        self.n_nodes = n_nodes
        self.capacity_pps = capacity_pps
        self.total_capacity_pps = n_nodes * capacity_pps
        self.reward_version = "v2"
        self.mask_threat = bool(mask_threat)
        self.obs_load = np.asarray(transitions["obs_load"], dtype=np.float64)
        self.obs_threat = np.asarray(transitions["obs_threat"], dtype=np.float64)
        self.next_load = np.asarray(transitions["next_load"], dtype=np.float64)
        if not (len(self.obs_load) == len(self.obs_threat) == len(self.next_load) > 0):
            raise ValueError("transitions arrays must be non-empty and of equal length")
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([MAX_OFFERED_RATE_FRACTION, MAX_THREAT_SCORE, MAX_CAPACITY_RATIO], dtype=np.float32),
            dtype=np.float32)
        self.action_space = spaces.Discrete(n_nodes)
        self._idx = 0

    def _get_obs(self, offered_rate, threat_score):
        needed = 0 if offered_rate <= 0 else np.ceil(offered_rate / self.capacity_pps)
        ratio = min(1.0, needed / self.n_nodes)
        thr = 0.0 if self.mask_threat else float(np.clip(threat_score, 0.0, 1.0))
        return np.array([min(offered_rate / self.total_capacity_pps, MAX_OFFERED_RATE_FRACTION), thr, ratio],
                        dtype=np.float32)

    def _draw(self):
        self._idx = int(self.np_random.integers(0, len(self.obs_load)))

    def _obs_now(self):
        return self._get_obs(float(self.obs_load[self._idx]), float(self.obs_threat[self._idx]))

    def step(self, action):
        n_active_nodes = int(action) + 1
        reward = reward_value(float(self.next_load[self._idx]), max(1, n_active_nodes), "v2",
                              self.n_nodes, self.capacity_pps)
        self._draw()
        return self._obs_now(), reward, True, False, {}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._draw()
        return self._obs_now(), {}


class PPOOrchestrator:
    """
    Wraps the PPO agent and its Gymnasium environment for fog node orchestration.
    """

    def __init__(self, n_nodes: int, capacity_pps: float, seed: int = 0,
                 reward_version: str = "v1", hyperparams: dict = None,
                 env_kind: str = "bandit", transitions: dict = None, mask_threat: bool = False):
        self.n_nodes = n_nodes
        self.capacity_pps = capacity_pps
        self.seed = seed
        self.reward_version = reward_version
        self.hyperparams = dict(PPO_HYPERPARAMS if hyperparams is None else hyperparams)
        self.env_kind = env_kind
        self.mask_threat = bool(mask_threat)
        if env_kind == "transition":
            if transitions is None:
                raise ValueError("env_kind='transition' needs `transitions`")
            self.env = FogTransitionEnv(n_nodes, capacity_pps, transitions, seed, mask_threat=mask_threat)
            self.reward_version = "v2"
        elif env_kind == "bandit":
            self.env = FogOrchestrationEnv(n_nodes, capacity_pps, seed, reward_version=reward_version)
        else:
            raise ValueError("env_kind must be 'bandit' or 'transition'")
        self.model = None

    def train(self, total_timesteps: int = 150_000, verbose: int = 1, callback=None) -> None:
        """Train the PPO agent (single learn() call, exactly as v6)."""
        self.model = sb3.PPO(
            "MlpPolicy",
            self.env,
            verbose=verbose,
            seed=self.seed,
            **self.hyperparams,
        )
        self.model.learn(total_timesteps=total_timesteps, callback=callback)

    def n_active_for(self, offered_rate_pps: float, threat_score: float = 0.0) -> int:
        """Number of nodes the trained policy activates for this load / threat."""
        if self.model is None:
            raise RuntimeError("PPOOrchestrator.train() must be called before n_active_for().")
        if self.mask_threat:
            threat_score = 0.0
        observation = self.env._get_obs(offered_rate_pps, threat_score)
        action, _ = self.model.predict(observation, deterministic=True)
        return int(min(int(action) + 1, self.n_nodes))

    def decide_nodes(self, nodes: list, offered_rate_pps: float, threat_score: float) -> dict:
        """
        Given current conditions, use the trained PPO model to decide how many
        nodes should be active and allocate load.

        Args:
            nodes: list of FogNode instances.
            offered_rate_pps: current total offered packet rate.
            threat_score: current threat score (0-1).

        Returns:
            dict with "allocations" and "sleep_node_ids".
        """
        n_active = self.n_active_for(offered_rate_pps, threat_score)

        active_node_ids = [node.node_id for node in nodes[:n_active]]
        sleeping_node_ids = [node.node_id for node in nodes[n_active:]]

        allocations = {}
        if n_active > 0:
            per_node_rate = offered_rate_pps / n_active
            for node_id in active_node_ids:
                allocations[node_id] = per_node_rate

        return {
            "allocations": allocations,
            "sleep_node_ids": sleeping_node_ids,
        }

    def save(self, path: str) -> None:
        """Save the trained PPO model."""
        if self.model is None:
            raise RuntimeError("Nothing to save — call train() first.")
        self.model.save(path)

    def load(self, path: str) -> None:
        """Load a previously trained PPO model."""
        self.model = sb3.PPO.load(path, env=self.env)


if __name__ == "__main__":
    # Smoke test: train a PPO orchestrator and test its decision-making
    print("Running PPOOrchestrator smoke test...")
    orchestrator = PPOOrchestrator(n_nodes=5, capacity_pps=20000, seed=123)
    orchestrator.train(total_timesteps=5000, verbose=0)
    print("Training complete.")

    test_nodes = [FogNode(i, 20000) for i in range(5)]
    # Test a low load scenario
    low_offered_rate = 10000.0 # Can be handled by 1 node
    decision_low = orchestrator.decide_nodes(test_nodes, low_offered_rate, threat_score=0.1)
    print(f"Low load decision: Active nodes: {sorted(decision_low['allocations'].keys())}, Sleeping nodes: {sorted(decision_low['sleep_node_ids'])}")

    # Test a high load scenario
    high_offered_rate = 80000.0 # Requires multiple nodes
    decision_high = orchestrator.decide_nodes(test_nodes, high_offered_rate, threat_score=0.8)
    print(f"High load decision: Active nodes: {sorted(decision_high['allocations'].keys())}, Sleeping nodes: {sorted(decision_high['sleep_node_ids'])}")
