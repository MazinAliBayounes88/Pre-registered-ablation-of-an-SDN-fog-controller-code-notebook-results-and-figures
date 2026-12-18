
import sys
sys.path.insert(0, '.')

import os
import numpy as np
import xgboost as xgb

from traffic_generator import TrafficGenerator, SCENARIOS


class ThreatScorer:
    """
    Wraps a binary XGBoost classifier that scores traffic intervals as
    benign (0) or DDoS-like (1). Stateless at inference time beyond the
    trained model itself — score() is a pure function of the features
    passed in.
    """

    FEATURE_NAMES = ["packet_rate_per_device_pps", "byte_rate_per_device_bps",
                      "packet_rate_utilization_ratio", "byte_rate_utilization_ratio"]

    def __init__(self):
        self.model: xgb.XGBClassifier = None

    @staticmethod
    def _compute_features(packet_rate_pps: float, byte_rate_bps: float,
                           bandwidth_mbps: float, packet_size_bytes: float,
                           num_devices: float) -> list:
        """
        Compute a COMBINED feature set: per-device rate (captures raw
        traffic intensity, invariant to bandwidth) PLUS
        bandwidth-utilization-ratio (captures link saturation,
        invariant to device count).

        DESIGN NOTE: earlier versions used ONLY per-device normalization
        (failed at high device counts, where the bandwidth cap makes
        traffic saturate at a near-constant value regardless of device
        count — see xgboost_threat_scorer.py's git history / thesis
        methodology log) and then ONLY bandwidth-utilization-ratio
        normalization (failed at LOW device counts on a large-capacity
        link, e.g. 50-100 devices at 1000 Mbps: verified empirically,
        F1=0.0 at 50/100 devices — both normal and DDoS traffic occupy
        such a tiny fraction of a 1000 Mbps link that the utilization
        ratio carries almost no discriminative signal). Neither single
        normalization is robust across the FULL range of device counts
        AND bandwidth values used in the actual experiment sweep.
        Combining both signals lets the tree-based classifier draw on
        whichever one is informative in a given (device_count,
        bandwidth) regime, and training across multiple bandwidth values
        (not just one fixed value) additionally prevents the earlier
        train/inference bandwidth-scale mismatch bug from recurring.

        Args:
            num_devices: REQUIRED again (per-device normalization needs
                it), in addition to bandwidth_mbps/packet_size_bytes
                (needed for the utilization-ratio component).
        """
        max_pps = (bandwidth_mbps * 1_000_000) / (packet_size_bytes * 8)
        max_bps = bandwidth_mbps * 1_000_000
        return [
            packet_rate_pps / num_devices,
            byte_rate_bps / num_devices,
            packet_rate_pps / max_pps,
            byte_rate_bps / max_bps,
        ]

    def build_training_set(
        self,
        seed: int,
        device_scales: list,
        bandwidth_values_mbps: list,
        packet_size_bytes: int,
        n_samples_per_scenario: int = 1000,
    ):
        """
        Synthesize a labeled training set across multiple device scales
        AND multiple bandwidth values (a full cross-product), using the
        combined per-device + utilization-ratio feature set.

        Returns:
            (X, y): X is an (n_samples, 4) feature array (see
                    FEATURE_NAMES); y is a binary label array
                    (1 = ddos, 0 = otherwise).
        """
        X, y = [], []
        for num_devices in device_scales:
            for bandwidth_mbps in bandwidth_values_mbps:
                for scenario in SCENARIOS:
                    gen = TrafficGenerator(seed=seed)
                    seq = gen.generate_sequence(
                        num_devices=num_devices,
                        packet_size_bytes=packet_size_bytes,
                        bandwidth_mbps=bandwidth_mbps,
                        scenario=scenario,
                        num_intervals=n_samples_per_scenario,
                    )
                    label = 1 if scenario == "ddos" else 0
                    for s in seq:
                        X.append(self._compute_features(
                            s["packet_rate_pps"], s["byte_rate_bps"],
                            bandwidth_mbps, packet_size_bytes, num_devices,
                        ))
                        y.append(label)

        return np.array(X, dtype=float), np.array(y, dtype=int)

    def train(
        self,
        seed: int = 123,
        device_scales: list = (50, 100, 200, 400),
        bandwidth_values_mbps: list = (100, 500, 1000),
        packet_size_bytes: int = 512,
        n_samples_per_scenario: int = 500,
    ) -> dict:
        """
        Train the XGBoost classifier on a freshly synthesized dataset
        spanning multiple device scales AND multiple bandwidth values
        (see build_training_set()).

        NOTE: n_samples_per_scenario default lowered from 1000 to 500
        compared to earlier versions, since the training set now spans
        a device_scales x bandwidth_values cross-product (4 x 3 = 12
        combinations x 3 scenarios), keeping total training set size
        and training time reasonable.

        Returns:
            dict with basic training diagnostics (train_accuracy,
            n_train_samples) for logging.
        """
        X, y = self.build_training_set(
            seed, list(device_scales), list(bandwidth_values_mbps),
            packet_size_bytes, n_samples_per_scenario,
        )

        self.model = xgb.XGBClassifier(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.1,
            eval_metric="logloss",
            random_state=seed,
        )
        self.model.fit(X, y)

        train_accuracy = float(self.model.score(X, y))
        return {"train_accuracy": train_accuracy, "n_train_samples": len(y)}

    def score(self, packet_rate_pps: float, byte_rate_bps: float,
              bandwidth_mbps: float, packet_size_bytes: float,
              num_devices: float) -> float:
        """
        Score a single interval's traffic features.

        Args:
            packet_rate_pps: this interval's offered packet rate.
            byte_rate_bps: this interval's offered byte rate.
            bandwidth_mbps, packet_size_bytes: link configuration
                (needed for the utilization-ratio component).
            num_devices: number of devices contributing this traffic
                (needed for the per-device-rate component) — REQUIRED
                again, since the combined feature set uses both signals.

        Returns:
            Threat probability in [0, 1].
        """
        if self.model is None:
            raise RuntimeError("ThreatScorer.train() must be called before score().")
        X = np.array([self._compute_features(
            packet_rate_pps, byte_rate_bps, bandwidth_mbps, packet_size_bytes,
            num_devices,
        )], dtype=float)
        return float(self.model.predict_proba(X)[0, 1])

    def save(self, path: str) -> None:
        """Save the trained model to disk (JSON format, XGBoost-native)."""
        if self.model is None:
            raise RuntimeError("Nothing to save — call train() first.")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.model.save_model(path)

    def load(self, path: str) -> None:
        """Load a previously trained model from disk."""
        self.model = xgb.XGBClassifier()
        self.model.load_model(path)


if __name__ == "__main__":
    # Minimal smoke test: train and sanity-check the scorer distinguishes
    # a clearly DDoS-shaped interval from a clearly benign one.
    scorer = ThreatScorer()
    diagnostics = scorer.train()
    print(f"[ThreatScorer] Trained. Diagnostics: {diagnostics}")

    benign_score = scorer.score(packet_rate_pps=2000, byte_rate_bps=2000 * 512 * 8,
                                 bandwidth_mbps=1000, packet_size_bytes=512, num_devices=100)
    attack_score = scorer.score(packet_rate_pps=24000, byte_rate_bps=24000 * 512 * 8,
                                 bandwidth_mbps=1000, packet_size_bytes=512, num_devices=100)
    print(f"[ThreatScorer] Score for a low-rate interval  : {benign_score:.3f}")
    print(f"[ThreatScorer] Score for a high-rate interval : {attack_score:.3f}")
