
from sdn_controller import LoadBalancingPolicy


class RoundRobinPolicy(LoadBalancingPolicy):
    """
    System 1: equal load split across all nodes, all nodes always
    active. No use of context (scenario, threat scores, predictions) —
    intentionally ignored, since System 1 represents the "no
    intelligence" baseline.
    """

    def decide(self, nodes: list, offered_rate_pps: float, context: dict) -> dict:
        """
        Split offered_rate_pps equally across every node in `nodes`,
        keep all nodes active (never sleep any node).

        Returns:
            dict with "allocations" (equal split) and empty
            "sleep_node_ids" (Round-Robin never sleeps nodes).
        """
        n_nodes = len(nodes)
        if n_nodes == 0:
            return {"allocations": {}, "sleep_node_ids": []}

        equal_share = offered_rate_pps / n_nodes
        allocations = {node.node_id: equal_share for node in nodes}

        return {
            "allocations": allocations,
            "sleep_node_ids": [],  # Round-Robin: every node always active
        }
