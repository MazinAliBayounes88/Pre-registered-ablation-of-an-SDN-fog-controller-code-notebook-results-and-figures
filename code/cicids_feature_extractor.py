
import os
import json
import numpy as np
import pandas as pd
from scipy import stats


# ------------------------------------------------------------------------------
# Fixed paths (must match Layer 0 / Step 1.0 locations)
# ------------------------------------------------------------------------------
RAW_DATA_DIR = "/content/drive/MyDrive/SDN_Fog_Thesis/data/raw_cicids2017"
FEATURES_DIR = "/content/drive/MyDrive/SDN_Fog_Thesis/data/extracted_features"
OUTPUT_FILE = os.path.join(FEATURES_DIR, "cicids_traffic_params.json")

# Which raw file represents pure benign traffic (used for "Normal" state),
# and which represents the DDoS attack pattern (used for "DDoS" state).
NORMAL_TRAFFIC_FILE = "Monday-WorkingHours.pcap_ISCX.csv"
DDOS_TRAFFIC_FILE = "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"

# All 8 raw files, used to compute attack ratios across the full week.
ALL_RAW_FILES = [
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
]


# ------------------------------------------------------------------------------
# Column resolution helper
# ------------------------------------------------------------------------------
def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace from all column names (CICIDS2017 CSVs are known
    to ship with stray leading spaces, e.g. ' Flow Packets/s')."""
    df.columns = [c.strip() for c in df.columns]
    return df


def _find_column(df: pd.DataFrame, candidates: list) -> str:
    """
    Return the first column name in `candidates` that exists in `df`
    (case-insensitive). Raises a clear error if none match, so a schema
    mismatch fails loudly instead of silently producing wrong statistics.
    """
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise KeyError(
        f"None of the expected columns {candidates} were found. "
        f"Available columns: {list(df.columns)[:15]}..."
    )


def _load_csv(filename: str) -> pd.DataFrame:
    """Load and clean one raw CICIDS2017 CSV file by name."""
    path = os.path.join(RAW_DATA_DIR, filename)
    df = pd.read_csv(path, low_memory=False)
    df = _clean_columns(df)
    return df


# ------------------------------------------------------------------------------
# 1) Normal traffic packet-rate distribution
# ------------------------------------------------------------------------------
def extract_normal_packet_rate_params() -> dict:
    """
    Fit a log-normal distribution to the flow packet-rate of purely benign
    traffic (Monday capture — no attacks were run that day). This
    distribution shapes the "Normal" operating state in the dynamic
    traffic generator.

    Returns:
        dict with keys: distribution, mu (shape), sigma (scale-related),
        and descriptive mean/std for reference/logging.
    """
    df = _load_csv(NORMAL_TRAFFIC_FILE)
    duration_col = _find_column(df, ["Flow Duration"])
    fwd_pkts_col = _find_column(df, ["Total Fwd Packets", "Tot Fwd Pkts"])
    bwd_pkts_col = _find_column(df, ["Total Backward Packets", "Tot Bwd Pkts"])

    duration_us = pd.to_numeric(df[duration_col], errors="coerce")
    fwd_pkts = pd.to_numeric(df[fwd_pkts_col], errors="coerce")
    bwd_pkts = pd.to_numeric(df[bwd_pkts_col], errors="coerce")
    total_pkts = fwd_pkts + bwd_pkts

    # IMPORTANT: we deliberately RECOMPUTE the packet rate ourselves from
    # raw packet counts and duration, instead of trusting CICIDS2017's own
    # precomputed "Flow Packets/s" column. Empirically, that column is a
    # known source of non-physical values (an exact 1,000,000 pps ceiling
    # affecting >1% of rows) that do NOT correlate with the flow's actual
    # recorded duration — filtering by duration alone (tested: only 452 of
    # 529,918 rows have duration <= 1ms) does not remove them. Recomputing
    # from the raw fwd/bwd packet counters avoids relying on that
    # apparently corrupted derived column.
    duration_s = duration_us / 1_000_000.0  # microseconds -> seconds

    # Require a non-degenerate duration (> 1ms) so the division is
    # numerically stable and represents a real, measurable flow.
    valid = (duration_s > 0.001) & total_pkts.notna() & duration_s.notna()
    rates = total_pkts[valid] / duration_s[valid]

    rates = rates.replace([np.inf, -np.inf], np.nan).dropna()
    rates = rates[rates > 0]  # log-normal requires strictly positive values

    # Trim (drop) the top/bottom 1% of values entirely, rather than
    # clipping them to the percentile boundary. Clipping would collapse
    # ~1% of samples onto a single repeated value (e.g. exactly at the
    # p99 boundary), creating an artificial point-mass spike that heavily
    # biases the log-normal MLE fit toward a much larger sigma than the
    # bulk of the data actually has. Trimming removes their influence on
    # the fit entirely instead of concentrating it at one point.
    p01, p99 = rates.quantile(0.01), rates.quantile(0.99)
    rates_clipped = rates[(rates >= p01) & (rates <= p99)]

    # scipy's lognorm.fit returns (shape, loc, scale); we fix loc=0 so the
    # distribution is a standard 2-parameter log-normal, easier to resample.
    shape, loc, scale = stats.lognorm.fit(rates_clipped, floc=0)

    return {
        "distribution": "lognormal",
        "shape_sigma": float(shape),
        "scale": float(scale),
        "sample_mean": float(rates_clipped.mean()),
        "sample_std": float(rates_clipped.std()),
        "clip_p01": float(p01),
        "clip_p99": float(p99),
        "source_file": NORMAL_TRAFFIC_FILE,
        "n_samples": int(len(rates_clipped)),
    }


# ------------------------------------------------------------------------------
# 2) DDoS attack packet-rate distribution
# ------------------------------------------------------------------------------
def extract_ddos_pattern_params() -> dict:
    """
    Fit a distribution to the flow packet-rate of rows labeled as DDoS in
    the Friday-Afternoon-DDoS capture. This shapes the attack-intensity
    burst pattern used by the "DDoS" operating state in the traffic
    generator.

    A beta distribution (bounded [0, 1] after min-max normalization) is
    used here instead of log-normal, since attack intensity is treated
    as a bounded ratio relative to the observed maximum, matching the
    beta-based threat-intensity approach agreed in the methodology.

    Returns:
        dict with keys: distribution, alpha, beta, and descriptive stats.
    """
    df = _load_csv(DDOS_TRAFFIC_FILE)
    label_col = _find_column(df, ["Label"])
    duration_col = _find_column(df, ["Flow Duration"])
    fwd_pkts_col = _find_column(df, ["Total Fwd Packets", "Tot Fwd Pkts"])
    bwd_pkts_col = _find_column(df, ["Total Backward Packets", "Tot Bwd Pkts"])

    is_attack = df[label_col].astype(str).str.strip().str.upper() != "BENIGN"

    duration_s = pd.to_numeric(df[duration_col], errors="coerce") / 1_000_000.0
    fwd_pkts = pd.to_numeric(df[fwd_pkts_col], errors="coerce")
    bwd_pkts = pd.to_numeric(df[bwd_pkts_col], errors="coerce")
    total_pkts = fwd_pkts + bwd_pkts

    # Same rationale as extract_normal_packet_rate_params(): recompute the
    # rate from raw packet counts and duration instead of trusting the
    # precomputed "Flow Packets/s" column.
    valid = is_attack & (duration_s > 0.001) & total_pkts.notna() & duration_s.notna()
    attack_rates = total_pkts[valid] / duration_s[valid]

    attack_rates = attack_rates.replace([np.inf, -np.inf], np.nan).dropna()
    attack_rates = attack_rates[attack_rates > 0]

    # Trim (drop) the top/bottom 1% of values entirely, rather than
    # clipping them to the percentile boundary — same rationale as
    # extract_normal_packet_rate_params(): clipping creates a point-mass
    # spike at the boundary that biases the fit.
    p01, p99 = attack_rates.quantile(0.01), attack_rates.quantile(0.99)
    attack_rates_clipped = attack_rates[(attack_rates >= p01) & (attack_rates <= p99)]

    # Normalize to [0, 1] so a beta distribution can be fit; the generator
    # rescales samples back up using the device-count/bandwidth parameters
    # at generation time (see traffic_generator.py).
    normalized = attack_rates_clipped / attack_rates_clipped.max()
    normalized = normalized.clip(1e-6, 1 - 1e-6)  # beta fit needs open (0,1)

    a, b, loc, scale = stats.beta.fit(normalized, floc=0, fscale=1)

    return {
        "distribution": "beta",
        "alpha": float(a),
        "beta": float(b),
        "raw_max_packet_rate": float(attack_rates_clipped.max()),
        "sample_mean": float(attack_rates_clipped.mean()),
        "sample_std": float(attack_rates_clipped.std()),
        "clip_p01": float(p01),
        "clip_p99": float(p99),
        "source_file": DDOS_TRAFFIC_FILE,
        "n_samples": int(len(attack_rates_clipped)),
    }


# ------------------------------------------------------------------------------
# 3) Attack-to-benign ratio per day
# ------------------------------------------------------------------------------
def extract_attack_ratios() -> dict:
    """
    Compute the proportion of attack vs. benign flows in each of the 8
    raw daily captures. Used to sanity-check and calibrate the scenario
    mix (Normal / Critical-Health / DDoS) used across experiments.

    Returns:
        dict mapping filename -> {total_flows, attack_flows, attack_ratio}
    """
    ratios = {}
    for fname in ALL_RAW_FILES:
        df = _load_csv(fname)
        label_col = _find_column(df, ["Label"])
        total = len(df)
        attacks = int((df[label_col].astype(str).str.strip().str.upper() != "BENIGN").sum())
        ratios[fname] = {
            "total_flows": total,
            "attack_flows": attacks,
            "attack_ratio": round(attacks / total, 6) if total > 0 else 0.0,
        }
        print(f"[Feature Extractor] {fname}: "
              f"{attacks}/{total} attack flows "
              f"({ratios[fname]['attack_ratio']:.2%})")
    return ratios


# ------------------------------------------------------------------------------
# 4) Packet-size statistics
# ------------------------------------------------------------------------------
def extract_packet_size_stats() -> dict:
    """
    Compute descriptive statistics of average packet size across the
    benign (Monday) capture. This is reference/context data only — the
    thesis's independent variable "Package size" (256-1024 bytes) is
    still controlled directly by the experimenter, not sampled from
    CICIDS2017; these stats simply document how the controlled range
    relates to real observed traffic.

    Returns:
        dict with mean/std/min/max/percentiles of packet size (bytes).
    """
    df = _load_csv(NORMAL_TRAFFIC_FILE)
    size_col = _find_column(
        df,
        ["Average Packet Size", "Avg Packet Size", "Packet Length Mean",
         "Average_Packet_Size"],
    )
    sizes = pd.to_numeric(df[size_col], errors="coerce")
    sizes = sizes.replace([np.inf, -np.inf], np.nan).dropna()
    sizes = sizes[sizes > 0]

    return {
        "mean": float(sizes.mean()),
        "std": float(sizes.std()),
        "min": float(sizes.min()),
        "max": float(sizes.max()),
        "p25": float(sizes.quantile(0.25)),
        "p50": float(sizes.quantile(0.50)),
        "p75": float(sizes.quantile(0.75)),
        "source_file": NORMAL_TRAFFIC_FILE,
        "n_samples": int(len(sizes)),
    }


# ------------------------------------------------------------------------------
# Orchestration: run all extractions once and save combined JSON
# ------------------------------------------------------------------------------
def run_feature_extraction(force: bool = False) -> dict:
    """
    Run the full extraction pipeline (steps 1-4 above) and save the
    combined result as a single JSON parameter file.

    Safe to re-run: if the output JSON already exists, extraction is
    skipped unless force=True, since these parameters only need to be
    computed once per raw dataset (they do not change between
    experiment runs).

    Args:
        force: if True, re-run extraction even if the output file
               already exists (useful after changing raw data).

    Returns:
        The combined parameters dict (also written to OUTPUT_FILE).
    """
    os.makedirs(FEATURES_DIR, exist_ok=True)

    if os.path.exists(OUTPUT_FILE) and not force:
        print(f"[Feature Extractor] Parameters already exist at "
              f"{OUTPUT_FILE} — skipping. Pass force=True to recompute.")
        with open(OUTPUT_FILE, "r") as f:
            return json.load(f)

    print("[Feature Extractor] Extracting normal traffic packet-rate distribution...")
    normal_params = extract_normal_packet_rate_params()

    print("[Feature Extractor] Extracting DDoS attack pattern distribution...")
    ddos_params = extract_ddos_pattern_params()

    print("[Feature Extractor] Computing attack ratios across all 8 days...")
    attack_ratios = extract_attack_ratios()

    print("[Feature Extractor] Computing packet-size statistics...")
    packet_size_stats = extract_packet_size_stats()

    combined = {
        "normal_traffic": normal_params,
        "ddos_pattern": ddos_params,
        "attack_ratios_by_day": attack_ratios,
        "packet_size_stats": packet_size_stats,
    }

    with open(OUTPUT_FILE, "w") as f:
        json.dump(combined, f, indent=2)

    print(f"[Feature Extractor] Saved combined parameters to: {OUTPUT_FILE}")
    print_summary(combined)
    return combined


# ------------------------------------------------------------------------------
# Clean, human-readable summary (separate from the verbose per-file logs
# printed during extraction, which get interleaved with library warnings).
# ------------------------------------------------------------------------------
def print_summary(params: dict) -> None:
    """
    Print a compact, clearly formatted summary of the extracted
    parameters. Intended to be the last thing printed after
    run_feature_extraction() finishes, so the key numbers are easy to
    scan without digging through per-file extraction logs.
    """
    n = params["normal_traffic"]
    d = params["ddos_pattern"]
    p = params["packet_size_stats"]
    ratios = params["attack_ratios_by_day"]

    print("\n" + "=" * 60)
    print("CICIDS2017 FEATURE EXTRACTION — SUMMARY")
    print("=" * 60)

    print("\nNormal traffic packet-rate (log-normal fit):")
    print(f"  sigma (shape) : {n['shape_sigma']:.4f}")
    print(f"  scale         : {n['scale']:.4f}")
    print(f"  sample mean   : {n['sample_mean']:.2f} pkts/s")
    print(f"  sample std    : {n['sample_std']:.2f} pkts/s")
    print(f"  clip [p01,p99]: [{n['clip_p01']:.2f}, {n['clip_p99']:.2f}] pkts/s")
    print(f"  n samples     : {n['n_samples']:,}")

    print("\nDDoS attack-intensity (beta fit, normalized):")
    print(f"  alpha         : {d['alpha']:.4f}")
    print(f"  beta          : {d['beta']:.4f}")
    print(f"  raw max rate  : {d['raw_max_packet_rate']:.2f} pkts/s")
    print(f"  sample mean   : {d['sample_mean']:.2f} pkts/s")
    print(f"  n samples     : {d['n_samples']:,}")

    print("\nPacket-size statistics (benign traffic reference):")
    print(f"  mean          : {p['mean']:.1f} bytes")
    print(f"  std           : {p['std']:.1f} bytes")
    print(f"  p25 / p50 / p75: {p['p25']:.1f} / {p['p50']:.1f} / {p['p75']:.1f} bytes")

    print("\nAttack ratio by day:")
    for fname, r in ratios.items():
        short_name = fname.replace(".pcap_ISCX.csv", "")
        print(f"  {short_name:45s} {r['attack_ratio']:>7.2%}  "
              f"({r['attack_flows']:,}/{r['total_flows']:,} flows)")

    print("=" * 60 + "\n")


if __name__ == "__main__":
    run_feature_extraction()
