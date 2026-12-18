
from enum import Enum


class NodeState(Enum):
    """Operating state of a fog node. Shared across all Path A modules."""
    ACTIVE = "active"
    SLEEP = "sleep"


# ------------------------------------------------------------------------------
# Default power-model parameters (Watts). These match typical values used
# in fog/edge energy-efficiency literature for small edge servers /
# gateway-class devices, and are exposed as module-level constants so they
# can be overridden or cited directly in the thesis's parameter table.
# ------------------------------------------------------------------------------
P_SLEEP_WATTS = 0.5    # deep low-power state; node cannot process traffic
P_IDLE_WATTS = 5.0     # active but at 0% utilization (baseline draw)
P_MAX_WATTS = 15.0     # active at 100% utilization

# Large fixed penalty (seconds) applied when offered load exceeds a node's
# service capacity, in lieu of a literal infinite/undefined M/M/1 delay.
DELAY_PENALTY_SEC = 1.0


def calculate_utilization(offered_rate_pps: float, capacity_pps: float) -> float:
    """
    Compute CPU utilization as offered load relative to processing
    capacity, clipped to [0, 1] (utilization cannot exceed 100% even if
    offered load exceeds capacity — the excess instead manifests as
    delay, via calculate_delay() below).

    Args:
        offered_rate_pps: packet rate (packets/sec) assigned to this node.
        capacity_pps: this node's maximum processing rate (packets/sec).

    Returns:
        Utilization fraction in [0.0, 1.0].
    """
    if capacity_pps <= 0:
        return 0.0
    return min(1.0, max(0.0, offered_rate_pps / capacity_pps))


def calculate_power(state: NodeState, utilization: float) -> float:
    """
    Instantaneous power draw P(t) in Watts, per the power model described
    in this module's header.

    Args:
        state: current NodeState (ACTIVE or SLEEP).
        utilization: CPU utilization in [0, 1] (ignored if SLEEP).

    Returns:
        Power in Watts.
    """
    if state == NodeState.SLEEP:
        return P_SLEEP_WATTS
    utilization = min(1.0, max(0.0, utilization))
    return P_IDLE_WATTS + (P_MAX_WATTS - P_IDLE_WATTS) * utilization


def calculate_energy(state: NodeState, utilization: float, interval_duration_sec: float) -> float:
    """
    Energy consumed (Joules) over one control interval, given a constant
    power draw for the interval's duration: E = P(t) * duration.

    Args:
        state: current NodeState.
        utilization: CPU utilization in [0, 1].
        interval_duration_sec: length of the control interval in seconds.

    Returns:
        Energy in Joules.
    """
    power_watts = calculate_power(state, utilization)
    return power_watts * interval_duration_sec


def calculate_delay(offered_rate_pps: float, capacity_pps: float) -> float:
    """
    Mean queueing delay (seconds) using the M/M/1 approximation.

    A node in SLEEP state cannot process traffic at all; callers must
    ensure offered_rate_pps is 0 for sleeping nodes (enforced by
    FogNode.process_load in fog_node.py) — this function only handles
    the ACTIVE-state queueing math.

    Args:
        offered_rate_pps: arrival rate lambda (packets/sec).
        capacity_pps: service rate mu (packets/sec).

    Returns:
        Delay in seconds. Returns DELAY_PENALTY_SEC if the node is
        overloaded (offered_rate_pps >= capacity_pps), since the M/M/1
        formula is undefined/infinite at and beyond that point.
    """
    if capacity_pps <= 0 or offered_rate_pps >= capacity_pps:
        return DELAY_PENALTY_SEC
    return 1.0 / (capacity_pps - offered_rate_pps)


def calculate_edp(total_energy_joules: float, mean_delay_sec: float) -> float:
    """
    Energy-Delay Product: the primary combined efficiency metric used to
    compare System 1-5. Lower EDP is better (less energy AND less delay).

    Args:
        total_energy_joules: cumulative energy over an experiment run.
        mean_delay_sec: mean per-interval delay over the same run.

    Returns:
        EDP (Joule-seconds).
    """
    return total_energy_joules * mean_delay_sec
