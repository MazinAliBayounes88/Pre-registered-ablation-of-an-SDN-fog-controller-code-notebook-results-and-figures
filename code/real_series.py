"""
real_series.py  (v9)
====================
Benign-load time series with REAL timestamps, built from the CICIDS2017 "GeneratedLabelledFlows" (a.k.a.
TrafficLabelling) CSVs. The "MachineLearningCSV" version used by v7/v8 has NO Timestamp column, which is why the LSTM
had nothing real to forecast; this module is the v9 fix.

What it produces
  * per working day (Monday..Friday) one series: packets/s of BENIGN flows, binned by flow start time;
  * a bank of non-overlapping windows, each normalised to mean 1 (so the simulator's calibrated load level is kept
    and only the *temporal shape* is real), split by DAY: train = Monday, Tuesday, Wednesday; test = Thursday, Friday.

Everything that is a choice is fixed here and in V9_PREREG.md BEFORE any run:
  - bin width: 5 s if the timestamps carry seconds, else 60 s (the native resolution of the file decides, not a result);
  - run length of a "real" run: 300 intervals (5 s bins) or 60 intervals (60 s bins);
  - winsorisation of bin values at the 99th percentile of the TRAIN days; multiplier floor 0.05;
  - timestamps written as 12-hour clock without AM/PM (known property of the CICIDS2017 CSVs): hours 1..7 are PM.

The loader never invents data: it raises when the files are missing or the timestamps cannot be parsed.
"""
import os
import re
import json
import glob
import numpy as np
import pandas as pd

TRAIN_DAYS = ("Monday", "Tuesday", "Wednesday")
TEST_DAYS = ("Thursday", "Friday")
ALL_DAYS = TRAIN_DAYS + TEST_DAYS
SEED_TRAIN_MIN = 20_000          # seeds >= this value use TRAIN days; every evaluation seed is below it
EVAL_SEED_OFFSET = 1001          # evaluation seed s -> window (s - 1001) mod W
TRAIN_SEED_OFFSET = 20_100
MIN_MULT = 0.05
WINSOR_Q = 0.99
DEFAULT_BANK_DIR = "/content/drive/MyDrive/SDN_Fog_Thesis/models/v9/real_series"

_DAY_RE = re.compile(r"^(monday|tuesday|wednesday|thursday|friday)", re.I)
_FORMATS = ("%m/%d/%Y %H:%M:%S", "%m/%d/%Y %H:%M", "%m/%d/%Y %I:%M:%S %p", "%m/%d/%Y %I:%M %p",
            "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M")


# ------------------------------------------------------------------------------------------ file discovery / reading
def _header(path):
    h = pd.read_csv(path, nrows=0, encoding="latin-1")
    return [c.strip() for c in h.columns]


def find_timestamped_files(raw_dir):
    """{day: [paths]} for every CSV under raw_dir whose header has Timestamp and Label (the TrafficLabelling files)."""
    out, seen = {}, []
    for p in sorted(glob.glob(os.path.join(raw_dir, "**", "*.csv"), recursive=True)):
        m = _DAY_RE.match(os.path.basename(p))
        if not m:
            continue
        try:
            cols = [c.lower() for c in _header(p)]
        except Exception:
            continue
        seen.append((os.path.basename(p), "timestamp" in cols))
        if "timestamp" in cols and "label" in cols:
            out.setdefault(m.group(1).capitalize(), []).append(p)
    if not out:
        raise FileNotFoundError(
            f"No CICIDS2017 CSV with a 'Timestamp' column found under {raw_dir}. The MachineLearningCSV files do NOT have one. "
            f"Download 'GeneratedLabelledFlows.zip' (TrafficLabelling) from https://www.unb.ca/cic/datasets/ids-2017.html, "
            f"unzip it into {raw_dir}/TrafficLabelling/ and run this again. Files seen: {seen[:10]}")
    return out


def _parse_timestamps(s: pd.Series):
    """Returns (datetime64 series, info dict). Tries the known formats; fixes the 12-hour-without-AM/PM clock."""
    s = s.astype(str).str.strip()
    fmt_used, t = None, None
    for fmt in _FORMATS:
        tt = pd.to_datetime(s, format=fmt, errors="coerce")
        if tt.notna().mean() > 0.99:
            fmt_used, t = fmt, tt
            break
    if t is None:
        raise ValueError(f"Cannot parse Timestamp values such as {s.iloc[:3].tolist()}")
    t = t[t.notna()]
    twelve_h_no_ampm = ("%p" not in fmt_used) and ("%H" in fmt_used) and (int(t.dt.hour.max()) <= 12)
    fix = bool(twelve_h_no_ampm)
    if fix:
        h = t.dt.hour
        t = t + pd.to_timedelta(np.where((h >= 1) & (h <= 7), 12, 0), unit="h")
    has_sec = bool(((t.dt.second != 0) | (t.dt.microsecond != 0)).mean() > 0.01)
    return t, {"format": fmt_used, "pm_fix_applied": fix, "native_resolution_s": 1 if has_sec else 60,
               "hour_min": int(t.dt.hour.min()), "hour_max": int(t.dt.hour.max())}


def _read_benign_packets(path):
    """Benign flows of one file: (timestamps, packets) with the info dict. Handles latin-1 and padded column names."""
    want = {"timestamp", "label", "total fwd packets", "total backward packets"}
    df = pd.read_csv(path, encoding="latin-1", low_memory=False, usecols=lambda c: c.strip().lower() in want)
    df.columns = [c.strip().lower() for c in df.columns]
    df = df[df["label"].astype(str).str.strip().str.upper() == "BENIGN"]
    pk = pd.to_numeric(df["total fwd packets"], errors="coerce").fillna(0) + pd.to_numeric(df["total backward packets"], errors="coerce").fillna(0)
    t, info = _parse_timestamps(df["timestamp"])
    pk = pk.loc[t.index]
    info["n_benign_flows"] = int(len(t))
    return t, pk.to_numpy(dtype=float), info


# ------------------------------------------------------------------------------------------ bank
class RealBank:
    """Per-day benign pps series + helpers. Build with build_bank(); persist with save()/load()."""

    def __init__(self, series: dict, meta: dict):
        self.series = {d: np.asarray(v, dtype=float) for d, v in series.items()}
        self.meta = dict(meta)
        self.bin_s = int(meta["bin_s"])
        self.n_real = int(meta["n_real"])
        self.clip = float(meta["winsor_clip_pps"])
        self._win_cache = {}

    # ---- series access
    def day_series(self, day, winsorised=True):
        x = self.series[day]
        return np.minimum(x, self.clip) if winsorised else x

    def split_series(self, split):
        """chronological concatenation of the days of the split (winsorised), plus day boundaries"""
        days = [d for d in (TRAIN_DAYS if split == "train" else TEST_DAYS) if d in self.series]
        parts = [self.day_series(d) for d in days]
        bounds = np.cumsum([len(p) for p in parts])
        return (np.concatenate(parts) if parts else np.zeros(0)), days, bounds

    # ---- windows
    def windows(self, split, n=None):
        """list of dicts {day, start, mult (mean-1, floored)} : non-overlapping windows of n bins, mean>0"""
        n = self.n_real if n is None else int(n)
        key = (split, n)
        if key in self._win_cache:
            return self._win_cache[key]
        out = []
        for d in (TRAIN_DAYS if split == "train" else TEST_DAYS):
            if d not in self.series:
                continue
            x = self.day_series(d)
            for k in range(len(x) // n):
                blk = x[k * n:(k + 1) * n]
                m = float(blk.mean())
                if m <= 0:
                    continue
                mult = np.maximum(blk / m, MIN_MULT)
                mult = mult / mult.mean()
                out.append({"day": d, "start": k * n, "mean_pps": m, "mult": mult})
        if not out:
            raise RuntimeError(f"no usable {split} windows of {n} bins (series too short?)")
        self._win_cache[key] = out
        return out

    def window_index(self, seed, n=None):
        split = "train" if seed >= SEED_TRAIN_MIN else "test"
        W = len(self.windows(split, n))
        off = TRAIN_SEED_OFFSET if split == "train" else EVAL_SEED_OFFSET
        return split, int((seed - off) % W), W

    def window_for(self, seed, n=None):
        split, i, _ = self.window_index(seed, n)
        w = self.windows(split, n)[i]["mult"]
        return w

    def window_table(self, split="test", n=None):
        return pd.DataFrame([{"window_id": i, "day": w["day"], "start_bin": w["start"], "mean_pps": w["mean_pps"]}
                             for i, w in enumerate(self.windows(split, n))])

    # ---- persistence
    def save(self, out_dir=DEFAULT_BANK_DIR):
        os.makedirs(out_dir, exist_ok=True)
        np.savez_compressed(os.path.join(out_dir, "real_series_bank.npz"), **self.series)
        with open(os.path.join(out_dir, "real_series_meta.json"), "w") as f:
            json.dump(self.meta, f, indent=2, default=str)
        return out_dir

    @classmethod
    def load(cls, out_dir=DEFAULT_BANK_DIR):
        z = np.load(os.path.join(out_dir, "real_series_bank.npz"))
        with open(os.path.join(out_dir, "real_series_meta.json")) as f:
            meta = json.load(f)
        return cls({k: z[k] for k in z.files}, meta)


def build_bank(raw_dir, force_bin_s=None, n_real=None):
    """Build the bank from raw TrafficLabelling CSVs. Bin width / run length follow the pre-registered rule."""
    files = find_timestamped_files(raw_dir)
    missing = [d for d in ALL_DAYS if d not in files]
    if missing:
        raise FileNotFoundError(f"TrafficLabelling files missing for {missing} (found days: {sorted(files)})")
    per_day, infos = {}, {}
    for d in ALL_DAYS:
        ts_all, pk_all, info_d = [], [], []
        for p in files[d]:
            t, pk, info = _read_benign_packets(p)
            ts_all.append(t); pk_all.append(pk); info_d.append({"file": os.path.basename(p), **info})
        per_day[d] = (pd.concat(ts_all), np.concatenate(pk_all))
        infos[d] = info_d
    native = max(i["native_resolution_s"] for d in infos for i in infos[d])
    bin_s = int(force_bin_s) if force_bin_s else (5 if native <= 1 else 60)
    n_real = int(n_real) if n_real else (300 if bin_s <= 5 else 60)
    series = {}
    for d in ALL_DAYS:
        t, pk = per_day[d]
        t0 = t.min().floor("min")
        sec = (t - t0).dt.total_seconds().to_numpy()
        idx = (sec // bin_s).astype(np.int64)
        nb = int(idx.max()) + 1
        series[d] = np.bincount(idx, weights=pk, minlength=nb) / float(bin_s)
    pool = np.concatenate([series[d] for d in TRAIN_DAYS])
    clip = float(np.quantile(pool[pool > 0], WINSOR_Q)) if (pool > 0).any() else float(pool.max())
    meta = {"bin_s": bin_s, "n_real": n_real, "native_resolution_s": native, "winsor_q": WINSOR_Q, "winsor_clip_pps": clip,
            "min_mult": MIN_MULT, "train_days": list(TRAIN_DAYS), "test_days": list(TEST_DAYS),
            "bins_per_day": {d: int(len(series[d])) for d in ALL_DAYS},
            "files": {d: infos[d] for d in ALL_DAYS},
            "attribution_note": "packets of a flow are attributed to the bin of the flow START time (Timestamp = flow start)"}
    bank = RealBank(series, meta)
    meta["n_train_windows"] = len(bank.windows("train"))
    meta["n_test_windows"] = len(bank.windows("test"))
    bank.meta = meta
    return bank


# ------------------------------------------------------------------------------------------ module-level bank
_BANK = None
BANK_DIR = DEFAULT_BANK_DIR


def set_bank(bank):
    global _BANK
    _BANK = bank


def get_bank():
    global _BANK
    if _BANK is None:
        _BANK = RealBank.load(BANK_DIR)
    return _BANK


def multipliers_for(seed, n_intervals):
    """Mean-1 real multiplier window for this seed (paired across systems and scales). Length n_intervals (bank.n_real)."""
    b = get_bank()
    w = b.window_for(int(seed), b.n_real)
    if n_intervals != len(w):
        raise ValueError(f"traffic_mode='real' needs num_intervals == {len(w)} (bank.n_real); got {n_intervals}")
    return w


def real_run_length():
    return get_bank().n_real


# ------------------------------------------------------------------------------------------ test stand-in (never used for results)
def make_mock_trafficlabelling(out_dir, seconds=False, flows_per_day=6000, seed=0):
    """Writes small CSVs that mimic the TrafficLabelling layout (padded column names, 12-hour clock without AM/PM, one
    latin-1 byte). FOR TESTS ONLY: the notebook never calls it and no reported number may come from it."""
    import datetime as dt
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    days = {"Monday": (dt.date(2017, 7, 3), ["Monday-WorkingHours.pcap_ISCX.csv"]),
            "Tuesday": (dt.date(2017, 7, 4), ["Tuesday-WorkingHours.pcap_ISCX.csv"]),
            "Wednesday": (dt.date(2017, 7, 5), ["Wednesday-workingHours.pcap_ISCX.csv"]),
            "Thursday": (dt.date(2017, 7, 6), ["Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
                                               "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv"]),
            "Friday": (dt.date(2017, 7, 7), ["Friday-WorkingHours-Morning.pcap_ISCX.csv",
                                             "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
                                             "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"])}
    attack_name = {"Monday": None, "Tuesday": "FTP-Patator", "Wednesday": "DoS Hulk", "Thursday": "Web Attack \x96 Brute Force",
                   "Friday": "DDoS"}
    for day, (date, fnames) in days.items():
        k = len(fnames)
        for fi, fn in enumerate(fnames):
            n = flows_per_day // k
            lo, hi = 8 * 3600 + fi * (9 * 3600 // k), 8 * 3600 + (fi + 1) * (9 * 3600 // k)
            # benign arrival intensity: slow daily cycle x AR(1) bursts -> real temporal structure
            grid = np.linspace(lo, hi, 400)
            ar = np.zeros(400)
            for t in range(1, 400):
                ar[t] = 0.95 * ar[t - 1] + 0.3 * rng.normal()
            lam = np.exp(ar) * (1.0 + 0.5 * np.sin(2 * np.pi * (grid - 8 * 3600) / (9 * 3600) * 2 + hash(day) % 5))
            prob = lam / lam.sum()
            sec = np.sort(rng.choice(grid, size=n, p=prob) + rng.uniform(0, grid[1] - grid[0], size=n))
            ts = []
            for s in sec:
                h, m, ss = int(s // 3600), int((s % 3600) // 60), int(s % 60)
                h12 = h if h <= 12 else h - 12                                   # 12-hour clock, no AM/PM (the CICIDS quirk)
                ts.append(f"{date.month}/{date.day}/{date.year} {h12}:{m:02d}" + (f":{ss:02d}" if seconds else ""))
            lab = np.where(rng.uniform(size=n) < (0.0 if attack_name[day] is None else 0.25), attack_name[day] or "BENIGN", "BENIGN")
            df = pd.DataFrame({
                "Flow ID": [f"10.0.0.{i%250}-10.0.1.{i%200}-{1000+i%5000}-80-6" for i in range(n)],
                " Source IP": [f"10.0.0.{i%250}" for i in range(n)], " Source Port": rng.integers(1024, 65000, n),
                " Destination IP": [f"10.0.1.{i%200}" for i in range(n)], " Destination Port": 80, " Protocol": 6,
                " Timestamp": ts, " Flow Duration": rng.integers(10, 5_000_000, n),
                " Total Fwd Packets": rng.integers(1, 40, n), " Total Backward Packets": rng.integers(0, 40, n),
                " Fwd Packet Length Mean": rng.uniform(0, 600, n), " Flow Bytes/s": np.where(rng.uniform(size=n) < 0.01, np.inf, rng.uniform(0, 1e6, n)),
                " Label": lab})
            df.to_csv(os.path.join(out_dir, fn), index=False, encoding="latin-1")
    return sorted(os.listdir(out_dir))
