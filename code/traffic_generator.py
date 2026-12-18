

import os
import json
import numpy as np


PARAMS_FILE = "/content/drive/MyDrive/SDN_Fog_Thesis/data/extracted_features/cicids_traffic_params.json"

# Valid scenario identifiers used consistently across the whole project
# (Layer 2 systems, Layer 3 experiment runner, Layer 4 statistics).
SCENARIOS = ("normal", "critical_health", "ddos")


class TrafficGenerator:
    """
    Generates dynamic per-interval traffic samples for one simulation run.

    A single instance is created per (system, device_scale, scenario, seed)
    combination by the Experiment Runner (Layer 3), so that every system
    (Round-Robin, ML-only, RL-only, XGBoost+PPO, LSTM+XGBoost+PPO) observes
    an IDENTICAL traffic realization for a given seed — this is what makes
    the paired t-test comparisons in Layer 4 statistically valid.
    """

    def __init__(self, params_file: str = PARAMS_FILE, seed: int = 0,
                 temporal: bool = False, ar_phi: float = 0.9, ar_sigma: float = 0.35,
                 diurnal_amp: float = 0.3, diurnal_period: int = 100, real_multipliers=None):
        """
        Args:
            params_file: path to the JSON produced by
                         cicids_feature_extractor.py.
            seed: random seed controlling this generator's entire sample
                  sequence (paired across systems — see class docstring).
            temporal: v7 ADDITION. False (default) = the original i.i.d.
                  generator; the random stream is IDENTICAL to v6, so all
                  v6 numbers remain reproducible. True = the benign load
                  is multiplied by a mean-1 temporal modulation
                  (log-AR(1) bursts + a slow sinusoidal "daily" cycle), so
                  consecutive intervals are correlated and a forecaster
                  (LSTM) has real structure to learn. The i.i.d. generator
                  has none, which is why the LSTM cannot beat a constant
                  predictor there.
            ar_phi, ar_sigma: AR(1) coefficient / stationary std of the
                  log-multiplier (temporal=True only).
            diurnal_amp, diurnal_period: amplitude (fraction) and period
                  (intervals) of the slow sinusoidal cycle.
        """
        if not os.path.exists(params_file):
            raise FileNotFoundError(
                f"CICIDS2017-derived parameters not found at {params_file}. "
                f"Run cicids_feature_extractor.py (Step 1.1) first."
            )

        with open(params_file, "r") as f:
            self.params = json.load(f)

        self.rng = np.random.default_rng(seed)
        self.seed = seed

        # v7: temporal-modulation state (unused when temporal=False).
        self.temporal = bool(temporal)
        self._ar_phi = float(ar_phi)
        self._ar_sigma = float(ar_sigma)
        self._diurnal_amp = float(diurnal_amp)
        self._diurnal_period = int(diurnal_period)
        self._ar_state = 0.0
        self._t = 0
        # v9: REAL temporal modulation (mean-1 multiplier window taken from CICIDS2017 with real timestamps,
        # see real_series.py). Consumes NO random numbers, so the rng stream equals the i.i.d. generator's.
        self._real = None if real_multipliers is None else np.asarray(real_multipliers, dtype=float)
        if self._real is not None:
            self.temporal = True

    # --------------------------------------------------------------------
    # Internal samplers, one per traffic component
    # --------------------------------------------------------------------
    def _sample_normal_rate(self, n: int) -> np.ndarray:
        """Sample n legitimate packet-rate values from the fitted
        log-normal distribution (Monday benign traffic).

        IMPORTANT: samples are clipped to the same empirical [P1, P99]
        bounds that were used to TRIM the training data during feature
        extraction (see cicids_feature_extractor.py). A standard MLE fit
        to trimmed data does not "know" the tail was removed — sampling
        from the fitted distribution's full, untruncated support can
        regenerate the same extreme values the trimming step was meant
        to eliminate (verified empirically: untruncated generation
        implied a ~171 pps/device average, ~2.7x higher than the trimmed
        training sample's true 64.17 pps/device mean). Clipping generated
        samples to the stored clip_p01/clip_p99 bounds keeps generation
        consistent with the empirically observed, trusted range.
        """
        p = self.params["normal_traffic"]
        sigma = p["shape_sigma"]
        scale = p["scale"]
        normal_samples = self.rng.normal(loc=np.log(scale), scale=sigma, size=n)
        rates = np.exp(normal_samples)
        return np.clip(rates, p["clip_p01"], p["clip_p99"])

    def _sample_ddos_intensity(self, n: int) -> np.ndarray:
        """Sample n normalized (0-1) DDoS intensity values from the fitted
        beta distribution, then rescale to real packet-rate units using
        the recorded maximum from the source capture."""
        p = self.params["ddos_pattern"]
        normalized = self.rng.beta(p["alpha"], p["beta"], size=n)
        return normalized * p["raw_max_packet_rate"]

    def _temporal_multiplier(self) -> float:
        """Mean-1 multiplicative modulation of the benign load.
        log-AR(1): z_t = phi*z_{t-1} + sqrt(1-phi^2)*sigma*eps  (stationary
        variance sigma^2); multiplier = exp(z_t - sigma^2/2) has mean 1.
        Times a slow sinusoid 1 + A*sin(2*pi*t/T)."""
        eps = float(self.rng.normal())
        self._ar_state = (self._ar_phi * self._ar_state
                          + np.sqrt(1.0 - self._ar_phi ** 2) * self._ar_sigma * eps)
        burst = float(np.exp(self._ar_state - 0.5 * self._ar_sigma ** 2))
        cycle = 1.0 + self._diurnal_amp * np.sin(2.0 * np.pi * self._t / self._diurnal_period)
        self._t += 1
        return burst * cycle

    # --------------------------------------------------------------------
    # Public generation API
    # --------------------------------------------------------------------
    def generate_interval(
        self,
        num_devices: int,
        packet_size_bytes: int,
        bandwidth_mbps: float,
        scenario: str,
        with_flows: bool = False,
    ) -> dict:
        """
        Generate ONE control interval's worth of traffic.

        v8: with_flows=True additionally returns the flow-level decomposition of the SAME
        interval ("flow_rate" pps and "flow_label" 0 benign / 1 attack, scaled by the same
        bandwidth cap). The random stream and every aggregate value are IDENTICAL to v7
        (the flows are derived from the same draws; no extra random numbers are consumed).

        Args:
            num_devices: number of active IoT devices (independent
                         variable; e.g. 50, 100, 200, 400).
            packet_size_bytes: controlled packet size in bytes
                               (independent variable; range 256-1024).
            bandwidth_mbps: available bandwidth in Mbps (independent
                            variable), used to cap the generated rate so
                            samples stay physically plausible.
            scenario: one of SCENARIOS — "normal", "critical_health", or
                      "ddos". Determines which underlying distribution(s)
                      the packet rate is drawn from.

        Returns:
            dict with:
                packet_rate_pps   : generated packets/second for this interval
                byte_rate_bps     : packet_rate_pps * packet_size_bytes * 8
                scenario          : echoed scenario label
                num_devices       : echoed device count
        """
        if scenario not in SCENARIOS:
            raise ValueError(f"scenario must be one of {SCENARIOS}, got '{scenario}'")

        # Legitimate load: sample ONE independent rate per device and sum
        # them, rather than scaling a single sample linearly by
        # num_devices. Linear scaling of one draw amplifies any extreme
        # value in the heavy-tailed log-normal distribution; summing
        # independent per-device draws is statistically sound (variance
        # grows with sqrt(n), not n) and mirrors how many independent
        # devices actually contribute traffic in reality.
        dev_rates = self._sample_normal_rate(n=num_devices)
        base_rate = float(dev_rates.sum())
        dev_mult = 1.0
        if self._real is not None:
            dev_mult = float(self._real[self._t % len(self._real)])
            self._t += 1
            base_rate *= dev_mult
        elif self.temporal:
            dev_mult = self._temporal_multiplier()
            base_rate *= dev_mult
        overlay_flows = None

        # v7: ground-truth decomposition of the interval's load, used ONLY
        # for evaluation (benign goodput, TP/FP). Convention (the generator
        # has no per-packet labels, so this is a modelling assumption):
        #   normal           : everything is benign
        #   critical_health  : everything is benign (legitimate, denser)
        #   ddos             : benign = the baseline demand `base_rate`;
        #                      attack = everything above it (the 1.2x surge
        #                      plus the Beta-distributed flood overlay).
        if scenario == "normal":
            packet_rate = base_rate
            benign_part, attack_part = packet_rate, 0.0

        elif scenario == "critical_health":
            # Critical-health traffic is legitimate but higher-priority /
            # denser than ordinary normal traffic; modeled as an uplift
            # over the base benign rate rather than a separate CICIDS
            # capture (CICIDS2017 has no health-specific traffic class).
            packet_rate = base_rate * 1.5
            benign_part, attack_part = packet_rate, 0.0

        else:  # "ddos"
            # DDoS traffic = an elevated proportional multiplier on the
            # legitimate base load (clearly above critical_health's 1.5x,
            # so the ordering ddos > critical_health > normal holds
            # reliably on average) PLUS a smaller stochastic attack
            # overlay for burst-like variability.
            #
            # CALIBRATION HISTORY: an earlier version used a large FIXED
            # additive attack term (200 sources x 8.0 amplification),
            # which produced a mean attack contribution (~44,000 pps)
            # that exceeded the bandwidth cap on every single interval —
            # collapsing the entire ddos distribution to a constant
            # value (std = 0.0), destroying all statistical variability
            # needed for later paired t-tests. The fix below instead
            # scales WITH the base_rate (proportional, not a fixed huge
            # constant), so it saturates the cap only during genuine
            # peak load rather than unconditionally.
            DDOS_BASE_MULTIPLIER = 2.2      # > critical_health's 1.5x
            N_ATTACK_SOURCES = 50
            ATTACK_AMPLIFICATION = 2.0

            _intens = self._sample_ddos_intensity(n=N_ATTACK_SOURCES)
            overlay_flows = _intens * ATTACK_AMPLIFICATION
            attack_overlay = float(_intens.sum()) * ATTACK_AMPLIFICATION
            packet_rate = (base_rate * DDOS_BASE_MULTIPLIER) + attack_overlay
            benign_part = base_rate
            attack_part = packet_rate - base_rate

        # Cap the generated rate so it never implies more traffic than the
        # given link bandwidth could physically carry at this packet size.
        max_physical_rate = (bandwidth_mbps * 1_000_000) / (packet_size_bytes * 8)
        pre_cap_rate = packet_rate
        packet_rate = float(min(packet_rate, max_physical_rate))
        cap_scale = (packet_rate / pre_cap_rate) if pre_cap_rate > 0 else 1.0

        byte_rate = packet_rate * packet_size_bytes * 8  # bits/sec

        out = {
            "packet_rate_pps": packet_rate,
            "byte_rate_bps": byte_rate,
            "scenario": scenario,
            "num_devices": num_devices,
            # v7 additions (ground truth, evaluation only):
            "benign_rate_pps": float(benign_part * cap_scale),
            "attack_rate_pps": float(attack_part * cap_scale),
        }
        if with_flows:
            # v8: flow-level decomposition of the very same interval.
            #   normal           : one benign flow per device
            #   critical_health  : one benign flow per device, x1.5 (legitimate, denser)
            #   ddos             : one benign flow per device  +  one "surge" attack flow per device
            #                      (the (2.2-1.0) x device-rate part of the surge)  +  the 50 overlay
            #                      attack flows. Sum of all flows == packet_rate_pps (before the cap).
            dr = dev_rates * dev_mult
            if scenario == "normal":
                fr, fl = dr, np.zeros(len(dr), dtype=np.int8)
            elif scenario == "critical_health":
                fr, fl = dr * 1.5, np.zeros(len(dr), dtype=np.int8)
            else:
                fr = np.concatenate([dr, dr * (2.2 - 1.0), overlay_flows])
                fl = np.concatenate([np.zeros(len(dr), dtype=np.int8), np.ones(len(dr), dtype=np.int8),
                                     np.ones(len(overlay_flows), dtype=np.int8)])
            out["flow_rate"] = fr * cap_scale
            out["flow_label"] = fl
        return out

    def generate_sequence(
        self,
        num_devices: int,
        packet_size_bytes: int,
        bandwidth_mbps: float,
        scenario: str,
        num_intervals: int,
        with_flows: bool = False,
    ) -> list:
        """
        Generate a full sequence of control intervals for one experiment
        run (e.g. 900 intervals, matching Table II of the methodology).

        Args:
            num_intervals: number of control intervals to generate
                           (e.g. 900, per the experimental parameters).

        Returns:
            List of per-interval dicts, in the same shape as
            generate_interval()'s return value, ready for consumption by
            the Path A simulation core (Layer 2).
        """
        return [
            self.generate_interval(
                num_devices=num_devices,
                packet_size_bytes=packet_size_bytes,
                bandwidth_mbps=bandwidth_mbps,
                scenario=scenario,
                with_flows=with_flows,
            )
            for _ in range(num_intervals)
        ]


if __name__ == "__main__":
    # Minimal smoke test: generate a short sequence for each scenario at
    # a fixed device scale, and print summary stats to confirm the
    # generator behaves sensibly before wiring it into Layer 2.
    gen = TrafficGenerator(seed=1)

    for scenario in SCENARIOS:
        seq = gen.generate_sequence(
            num_devices=100,
            packet_size_bytes=512,
            bandwidth_mbps=100,
            scenario=scenario,
            num_intervals=10,
        )
        rates = [s["packet_rate_pps"] for s in seq]
        print(f"[Smoke Test] scenario={scenario:16s} "
              f"mean_pps={np.mean(rates):10.2f}  "
              f"min={min(rates):10.2f}  max={max(rates):10.2f}")

def make_traffic_generator(seed: int, traffic_mode: str = "iid", n_intervals: int = None, **kw):
    """v9: single place that builds the generator for a traffic mode: 'iid', 'temporal' (synthetic AR(1)+cycle, the
    v7/v8 construction) or 'real' (mean-1 window of the real CICIDS2017 benign-load series, seed -> window)."""
    if traffic_mode == "real":
        import real_series
        n = n_intervals if n_intervals is not None else real_series.real_run_length()
        return TrafficGenerator(seed=seed, real_multipliers=real_series.multipliers_for(seed, n), **kw)
    return TrafficGenerator(seed=seed, temporal=(traffic_mode == "temporal"), **kw)
