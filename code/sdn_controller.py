
from abc import ABC, abstractmethod

from fog_node import FogNode
from energy_delay_model import NodeState


class LoadBalancingPolicy(ABC):
    """
    Abstract interface every System's decision logic must implement.
    SDNController calls decide() once per control interval and applies
    whatever allocation/sleep-wake decision it returns — the controller
    has no opinion on HOW that decision was made (round-robin, XGBoost
    threat score, PPO action, or any combination).
    """

    @abstractmethod
    def decide(self, nodes: list, offered_rate_pps: float, context: dict) -> dict:
        """
        Args:
            nodes: list of FogNode instances managed by this controller.
            offered_rate_pps: total incoming packet rate for this
                              interval, BEFORE it is split across nodes.
            context: dict of extra signals a policy may use, e.g.
                     {"scenario": "ddos", "byte_rate_bps": ...,
                      "history": [...]}. Simple policies (Round-Robin)
                     ignore this entirely; ML/RL-based policies read
                     from it as needed.

        Returns:
            dict with:
                "allocations": {node_id: assigned_rate_pps, ...} — must
                    sum to offered_rate_pps and must assign 0 to any
                    node this policy decides should be asleep.
                "sleep_node_ids": list of node_ids to put to sleep this
                    interval (nodes not in this list that are currently
                    asleep will be woken).
        """
        raise NotImplementedError


class SDNController:
    """
    Orchestrates a fixed set of FogNode instances for one experiment run.
    Created fresh (nodes reset) at the start of every (system, scale,
    scenario, seed) combination by experiment_runner.py (Layer 3).
    """

    def __init__(self, nodes: list, policy: LoadBalancingPolicy, interval_duration_sec: float = 1.0):
        """
        Args:
            nodes: list of FogNode instances this controller manages.
            policy: a LoadBalancingPolicy implementation determining
                    routing/sleep decisions each interval (this is the
                    only thing that differs between System 1-5).
            interval_duration_sec: duration of one control interval, in
                                   seconds, passed through to each
                                   FogNode.process_load() call.
        """
        self.nodes = {node.node_id: node for node in nodes}
        self.policy = policy
        self.interval_duration_sec = interval_duration_sec

    def step(self, offered_rate_pps: float, context: dict = None) -> dict:
        """
        Process ONE control interval: ask the policy for a decision,
        apply sleep/wake transitions, route load to each node via direct
        in-memory calls (FogNode.process_load), and aggregate the
        resulting per-node metrics into interval-level totals.

        Args:
            offered_rate_pps: total incoming packet rate for this
                              interval (from traffic_generator.py).
            context: optional extra signals for the policy (scenario
                     label, threat scores, historical rates, etc.).

        Returns:
            dict with:
                total_energy_joules, mean_delay_sec (across active
                nodes this interval), n_active_nodes, n_overloaded,
                per_node: list of each FogNode.process_load() result.
        """
        context = context or {}
        node_list = list(self.nodes.values())

        decision = self.policy.decide(node_list, offered_rate_pps, context)
        allocations = decision["allocations"]
        sleep_ids = set(decision.get("sleep_node_ids", []))

        # Apply sleep/wake transitions BEFORE routing load, so
        # process_load()'s assertion (no load to sleeping nodes) is
        # always consistent with the policy's own decision.
        for node_id, node in self.nodes.items():
            if node_id in sleep_ids:
                node.sleep()
            else:
                node.wake()

        interval_energy = 0.0
        interval_delays = []
        per_node_results = []

        for node_id, node in self.nodes.items():
            rate = allocations.get(node_id, 0.0)
            result = node.process_load(rate, self.interval_duration_sec)
            per_node_results.append(result)
            interval_energy += result["energy_joules"]
            if node.is_active():
                interval_delays.append(result["delay_sec"])

        mean_delay = sum(interval_delays) / len(interval_delays) if interval_delays else 0.0
        n_active = sum(1 for n in self.nodes.values() if n.is_active())
        n_overloaded = sum(1 for r in per_node_results if r["overloaded"])

        return {
            "total_energy_joules": interval_energy,
            "mean_delay_sec": mean_delay,
            "n_active_nodes": n_active,
            "n_overloaded": n_overloaded,
            "per_node": per_node_results,
            # v7 addition: the rate actually routed to each node this
            # interval ({node_id: pps}); needed for packet-weighted delay
            # and for the served-fraction (goodput) calculation.
            "allocations": {nid: float(allocations.get(nid, 0.0)) for nid in self.nodes},
        }

    def reset(self) -> None:
        """Reset every managed node's cumulative statistics and wake
        them all, ready for a fresh experiment run."""
        for node in self.nodes.values():
            node.reset_stats()
            node.wake()

    def cumulative_stats(self) -> dict:
        """
        Aggregate cumulative energy/delay across ALL nodes and ALL
        intervals processed so far in the current run. Called by
        experiment_runner.py at the end of a run to compute this run's
        final Energy / Delay / EDP for one (system, scale, scenario,
        seed) combination.

        Returns:
            dict with total_energy_joules, mean_delay_sec (averaged
            across nodes' own per-node means), and edp (via
            energy_delay_model.calculate_edp).
        """
        from energy_delay_model import calculate_edp

        total_energy = sum(n.total_energy_joules for n in self.nodes.values())
        node_mean_delays = [n.mean_delay_sec() for n in self.nodes.values()
                             if n.n_intervals_processed > 0]
        mean_delay = sum(node_mean_delays) / len(node_mean_delays) if node_mean_delays else 0.0

        return {
            "total_energy_joules": total_energy,
            "mean_delay_sec": mean_delay,
            "edp": calculate_edp(total_energy, mean_delay),
        }
