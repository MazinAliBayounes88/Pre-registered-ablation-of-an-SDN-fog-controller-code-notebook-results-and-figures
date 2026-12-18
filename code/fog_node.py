

import sys
sys.path.insert(0, '.')

from energy_delay_model import (
    NodeState,
    calculate_utilization,
    calculate_energy,
    calculate_delay,
)


class FogNode:
    """
    A single fog computing node. Tracks its own state (ACTIVE/SLEEP),
    processes an offered packet load once per control interval, and
    accumulates energy/delay statistics over the course of an experiment
    run.

    One FogNode instance is created per simulated node (e.g. 5 nodes per
    experiment, per the methodology's fog-node count), and lives for the
    duration of a single (system, device_scale, scenario, seed) run.
    """

    def __init__(self, node_id: int, capacity_pps: float):
        """
        Args:
            node_id: integer identifier for this node (0-indexed), used
                     for logging and for SDNController's routing table.
            capacity_pps: this node's maximum processing rate
                          (packets/sec) when ACTIVE.
        """
        self.node_id = node_id
        self.capacity_pps = capacity_pps
        self.state = NodeState.ACTIVE

        # Cumulative statistics over the current experiment run, reset by
        # reset_stats(). These are what experiment_runner.py (Layer 3)
        # reads at the end of a run to compute per-system energy/delay/EDP.
        self.total_energy_joules = 0.0
        self.total_delay_sec = 0.0
        self.n_intervals_processed = 0
        self.n_intervals_overloaded = 0

    def wake(self) -> None:
        """Transition this node to ACTIVE state."""
        self.state = NodeState.ACTIVE

    def sleep(self) -> None:
        """Transition this node to SLEEP state (cannot process traffic
        while asleep — any load routed here while sleeping is a routing
        error the caller, SDNController, must not allow)."""
        self.state = NodeState.SLEEP

    def is_active(self) -> bool:
        return self.state == NodeState.ACTIVE

    def process_load(self, offered_rate_pps: float, interval_duration_sec: float) -> dict:
        """
        Process one control interval's worth of offered traffic on this
        node, update cumulative statistics, and return this interval's
        metrics.

        Args:
            offered_rate_pps: packet rate (packets/sec) routed to this
                              node for this interval by SDNController.
                              Must be 0 if this node is SLEEP (enforced
                              below via an assertion — SDNController is
                              responsible for never routing load to a
                              sleeping node).
            interval_duration_sec: length of this control interval, in
                                   seconds (e.g. matching the traffic
                                   generator's per-interval granularity).

        Returns:
            dict with keys: node_id, state, utilization, power_watts,
            energy_joules, delay_sec, overloaded (bool).
        """
        if self.state == NodeState.SLEEP:
            assert offered_rate_pps == 0, (
                f"Routing error: node {self.node_id} is SLEEP but was "
                f"offered {offered_rate_pps} pps. SDNController must not "
                f"route traffic to sleeping nodes."
            )
            utilization = 0.0
            delay_sec = 0.0
            energy_joules = calculate_energy(self.state, utilization, interval_duration_sec)
        else:
            utilization = calculate_utilization(offered_rate_pps, self.capacity_pps)
            delay_sec = calculate_delay(offered_rate_pps, self.capacity_pps)
            energy_joules = calculate_energy(self.state, utilization, interval_duration_sec)

        overloaded = offered_rate_pps >= self.capacity_pps and self.state == NodeState.ACTIVE

        # Update cumulative run statistics.
        self.total_energy_joules += energy_joules
        self.total_delay_sec += delay_sec
        self.n_intervals_processed += 1
        if overloaded:
            self.n_intervals_overloaded += 1

        return {
            "node_id": self.node_id,
            "state": self.state.value,
            "utilization": utilization,
            "energy_joules": energy_joules,
            "delay_sec": delay_sec,
            "overloaded": overloaded,
        }

    def mean_delay_sec(self) -> float:
        """Mean per-interval delay over all intervals processed so far
        in the current run. Returns 0.0 if no intervals processed yet."""
        if self.n_intervals_processed == 0:
            return 0.0
        return self.total_delay_sec / self.n_intervals_processed

    def reset_stats(self) -> None:
        """Reset cumulative statistics. Called by experiment_runner.py
        (Layer 3) at the start of each new (system, scale, scenario,
        seed) run so runs never leak state into one another."""
        self.total_energy_joules = 0.0
        self.total_delay_sec = 0.0
        self.n_intervals_processed = 0
        self.n_intervals_overloaded = 0

    def __repr__(self) -> str:
        return (f"FogNode(id={self.node_id}, state={self.state.value}, "
                f"capacity={self.capacity_pps:.0f}pps)")
