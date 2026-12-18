"""
flow_pool.py  --  v8: flow-level labelled traffic + flow-level threat detector.

WHY THIS FILE EXISTS
--------------------
v7 had no per-flow ground truth: the detector scored a whole 1-second interval
and the only mitigation available was to drop the same fraction of EVERYTHING in
a flagged interval (the "70 %" rule), which removes benign traffic by construction.
v8 replaces that with a real classification problem:

  * A FlowPool holds real CICIDS2017 flow records (benign + DDoS) with their labels.
  * An XGBoost flow classifier is trained on a TRAIN partition of the pool and
    scored on a disjoint TEST partition (contiguous blocks, so neighbouring flows
    of one capture burst do not leak across the split).
  * During a simulation interval, every flow of the interval (device flows, the
    DDoS "surge" flows, the DDoS overlay flows -- see traffic_generator.py) is
    given the detector score of a TEST-partition pool flow of the SAME CLASS and
    a SIMILAR PACKET RATE ("rate-matched replay"). The interval's aggregate load
    is therefore unchanged; only the detector sees realistic per-flow features.
  * Mitigation drops flows whose score exceeds tau; benign flows that are flagged
    are real false positives and dropped attack flows are real true positives.

HONEST SCOPE
------------
* Rate-matched replay is a MODELLING CONVENTION (documented in the paper).
* Flow-level DDoS detection on CICIDS2017 is easy; `evasion_rho` lets a fraction of
  attack flows borrow BENIGN feature records to make the detector's job harder.
  It is a knob, not a measured evasion rate.
* source == "synthetic" is a TEST STAND-IN used only by the sandbox smoke tests; the
  notebook refuses to run FULL with it.
"""
import os
import json
import numpy as np

FLOW_SEED = 20260101            # fixed split seed (pool partition), independent of experiment seeds
BLOCK = 500                     # rows per contiguous block for the train/test split
TEST_FRACTION = 0.30

# short name -> acceptable CICIDS2017 column spellings (matched after stripping blanks, case-insensitive)
COLS = {
    "duration":  ["Flow Duration"],
    "fwd_pkts":  ["Total Fwd Packets", "Tot Fwd Pkts"],
    "bwd_pkts":  ["Total Backward Packets", "Tot Bwd Pkts"],
    "fwd_len":   ["Total Length of Fwd Packets", "TotLen Fwd Pkts"],
    "bwd_len":   ["Total Length of Bwd Packets", "TotLen Bwd Pkts"],
    "pkt_std":   ["Packet Length Std", "Pkt Len Std"],
    "iat_mean":  ["Flow IAT Mean"],
    "iat_std":   ["Flow IAT Std"],
    "syn":       ["SYN Flag Count"],
    "ack":       ["ACK Flag Count"],
    "psh":       ["PSH Flag Count"],
    "fin":       ["FIN Flag Count"],
    "win_f":     ["Init_Win_bytes_forward", "Init Fwd Win Byts"],
    "win_b":     ["Init_Win_bytes_backward", "Init Bwd Win Byts"],
    "label":     ["Label"],
}
CORE = ("duration", "fwd_pkts", "bwd_pkts", "fwd_len", "bwd_len", "label")


def _resolve(columns):
    low = {c.strip().lower(): c for c in columns}
    out = {}
    for k, cands in COLS.items():
        for cand in cands:
            if cand.lower() in low:
                out[k] = low[cand.lower()]
                break
    return out


def _wanted_names():
    s = set()
    for cands in COLS.values():
        for c in cands:
            s.add(c.lower())
    return s


def _features_from_frame(df, colmap):
    """Return (X, feature_names, rate_pps) for the rows of df (all rows kept; caller filters)."""
    import pandas as pd
    num = lambda k: pd.to_numeric(df[colmap[k]], errors="coerce").to_numpy(dtype=float)
    dur_s = num("duration") / 1e6
    fp, bp = num("fwd_pkts"), num("bwd_pkts")
    fl, bl = num("fwd_len"), num("bwd_len")
    pk = fp + bp
    by = fl + bl
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = pk / dur_s
        brate = by / dur_s
        mlen = by / np.maximum(pk, 1.0)
        ratio = fp / (bp + 1.0)
    feats = {
        "log_rate_pps": np.log10(np.maximum(rate, 1e-6)),
        "log_byte_rate": np.log10(np.maximum(brate, 1e-6)),
        "mean_pkt_len": mlen,
        "log_fwd_bwd_ratio": np.log10(ratio + 1e-6),
        "log_duration_s": np.log10(np.maximum(dur_s, 1e-6)),
        "log_total_pkts": np.log10(np.maximum(pk, 1.0)),
    }
    if "pkt_std" in colmap:
        feats["pkt_len_std"] = num("pkt_std")
    if "iat_mean" in colmap:
        feats["log_iat_mean"] = np.log10(np.maximum(num("iat_mean"), 1.0))
    if "iat_std" in colmap:
        feats["log_iat_std"] = np.log10(np.maximum(num("iat_std"), 1.0))
    for k in ("syn", "ack", "psh", "fin"):
        if k in colmap:
            feats[k + "_flags"] = num(k)
    if "win_f" in colmap:
        feats["log_init_win_f"] = np.log10(np.maximum(num("win_f"), 0.0) + 1.0)
    if "win_b" in colmap:
        feats["log_init_win_b"] = np.log10(np.maximum(num("win_b"), 0.0) + 1.0)
    names = list(feats.keys())
    X = np.column_stack([feats[n] for n in names]).astype(np.float32)
    return X, names, rate


def _resolve_file(raw_dir, fname):
    """Exact name first, then a case-insensitive match (the Kaggle mirror is not consistent about capitalisation)."""
    p = os.path.join(raw_dir, fname)
    if os.path.exists(p):
        return p
    low = {f.lower(): f for f in os.listdir(raw_dir)}
    if fname.lower() in low:
        return os.path.join(raw_dir, low[fname.lower()])
    raise FileNotFoundError(f"{fname} not found in {raw_dir}; files present: {sorted(low.values())[:12]}")


class FlowPool:
    """Test-partition flows (sorted by packet rate, per class) with their detector scores."""

    def __init__(self):
        self.rate = {0: np.zeros(0), 1: np.zeros(0)}      # sorted packet rates per class (test partition)
        self.score = {0: np.zeros(0), 1: np.zeros(0)}     # detector score aligned with self.rate
        self.meta = {}
        self.model = None
        self.feature_names = []
        self.window = 3

    # ------------------------------------------------------------------ build
    @classmethod
    def _from_arrays(cls, X, y, rate, feature_names, source, seed, extra_meta=None):
        import xgboost as xgb
        n = len(y)
        # contiguous-block split: block id -> train/test, deterministic given FLOW_SEED
        nb = int(np.ceil(n / BLOCK))
        rng = np.random.default_rng(FLOW_SEED)
        is_test_block = rng.random(nb) < TEST_FRACTION
        test = np.repeat(is_test_block, BLOCK)[:n]
        tr, te = ~test, test
        if min(int(y[tr].sum()), int((1 - y[tr]).sum()), int(y[te].sum()), int((1 - y[te]).sum())) < 20:
            raise ValueError("flow pool too small: need >= 20 flows of each class in both partitions")
        model = xgb.XGBClassifier(n_estimators=120, max_depth=6, learning_rate=0.1, subsample=0.9,
                                  tree_method="hist", eval_metric="logloss", random_state=seed, n_jobs=2)
        model.fit(X[tr], y[tr])
        p_te = model.predict_proba(X[te])[:, 1]
        y_te = y[te]
        pred = p_te > 0.5
        tp = int(((pred == 1) & (y_te == 1)).sum()); fp = int(((pred == 1) & (y_te == 0)).sum())
        fn = int(((pred == 0) & (y_te == 1)).sum()); tn = int(((pred == 0) & (y_te == 0)).sum())
        prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
        try:
            from sklearn.metrics import roc_auc_score
            auc = float(roc_auc_score(y_te, p_te))
        except Exception:
            auc = float("nan")
        pool = cls()
        pool.model = model
        pool.feature_names = list(feature_names)
        r_te = rate[te]
        for c in (0, 1):
            m = y_te == c
            order = np.argsort(r_te[m], kind="stable")
            pool.rate[c] = r_te[m][order].astype(np.float64)
            pool.score[c] = p_te[m][order].astype(np.float32)
        pool.window = max(3, int(0.002 * min(len(pool.rate[0]), len(pool.rate[1]))))
        pool.meta = {
            "source": source, "n_train": int(tr.sum()), "n_test": int(te.sum()),
            "n_test_benign": int((y_te == 0).sum()), "n_test_attack": int((y_te == 1).sum()),
            "offline_flow_accuracy": (tp + tn) / max(tp + tn + fp + fn, 1),
            "offline_precision": prec, "offline_recall": rec,
            "offline_fpr": fp / max(fp + tn, 1), "offline_auc": auc,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "features": list(feature_names),
            "split": f"contiguous blocks of {BLOCK} rows, {int(TEST_FRACTION*100)} % test, seed {FLOW_SEED}",
        }
        if extra_meta:
            pool.meta.update(extra_meta)
        return pool

    @classmethod
    def from_cicids(cls, raw_dir, benign_files, attack_file, attack_label="DDoS",
                    max_per_class=250_000, seed=123):
        """Build from the raw CICIDS2017 CSVs (benign_files: list of CSV names; attack_file: the DDoS CSV)."""
        import pandas as pd
        want = _wanted_names()
        parts = {0: [], 1: []}                      # class -> list of (X, names, rate)
        files = [(f, "benign") for f in benign_files] + [(attack_file, "attack")]
        for fname, kind in files:
            path = _resolve_file(raw_dir, fname)
            df = pd.read_csv(path, low_memory=False, usecols=lambda c: c.strip().lower() in want)
            colmap = _resolve(df.columns)
            missing = [k for k in CORE if k not in colmap]
            if missing:
                raise KeyError(f"{fname}: required CICIDS columns missing: {missing}; found {list(df.columns)[:12]}")
            lab = df[colmap["label"]].astype(str).str.strip()
            X, names, rate = _features_from_frame(df, colmap)
            dur_s = pd.to_numeric(df[colmap["duration"]], errors="coerce").to_numpy() / 1e6
            ok = np.isfinite(X).all(axis=1) & np.isfinite(rate) & (rate > 0) & (dur_s > 0.001)
            is_att = (lab.str.lower() == attack_label.lower()).to_numpy()
            is_ben = (lab.str.upper() == "BENIGN").to_numpy()
            if kind == "benign":
                m = ok & is_ben
                parts[0].append((X[m], names, rate[m]))
            else:
                parts[1].append((X[ok & is_att], names, rate[ok & is_att]))
                parts[0].append((X[ok & is_ben], names, rate[ok & is_ben]))   # same-day benign of the attack capture
        common = [n for n in parts[0][0][1] if all(n in nm for _, nm, _ in parts[0] + parts[1])]
        if len(common) < 5:
            raise ValueError(f"fewer than 5 common flow features across the CICIDS files: {common}")
        Xs, ys, rs = [], [], []
        for c in (0, 1):
            Xc = np.concatenate([x[:, [nm.index(n) for n in common]] for x, nm, _ in parts[c]])
            rc = np.concatenate([r for _, _, r in parts[c]])
            if len(Xc) > max_per_class:                 # regular stride keeps the temporal order
                step = int(np.ceil(len(Xc) / max_per_class))
                Xc, rc = Xc[::step], rc[::step]
            Xs.append(Xc); ys.append(np.full(len(Xc), c, dtype=int)); rs.append(rc)
        X = np.concatenate(Xs); y = np.concatenate(ys); r = np.concatenate(rs)
        names_ref = common
        return cls._from_arrays(X, y, r, names_ref, "cicids2017", seed,
                                {"benign_files": list(benign_files), "attack_file": attack_file})

    @classmethod
    def synthetic(cls, n_per_class=20000, seed=123, overlap=0.15):
        """SANDBOX STAND-IN with a CICIDS-like schema. NEVER used for reported results."""
        rng = np.random.default_rng(seed)
        def block(n, attack):
            rate = np.exp(rng.normal(np.log(60.0 if not attack else 900.0), 1.4 if not attack else 1.1, n))
            mlen = rng.normal(380 if not attack else 120, 120 if not attack else 80, n).clip(40, 1500)
            dur = np.exp(rng.normal(np.log(2.0), 1.5, n)) if not attack else np.exp(rng.normal(np.log(0.05), 1.2, n))
            ratio = rng.lognormal(0.0, 0.5 if not attack else 0.3, n)
            syn = rng.binomial(1, 0.1 if not attack else 0.7, n).astype(float)
            ack = rng.binomial(1, 0.8 if not attack else 0.3, n).astype(float)
            # a fraction of the attack flows is drawn from the BENIGN law -> overlap (detector is not perfect)
            return rate, mlen, dur, ratio, syn, ack
        rb = block(n_per_class, False)
        ra = block(n_per_class, True)
        swap = rng.random(n_per_class) < overlap
        ra = tuple(np.where(swap, b, a) for a, b in zip(ra, rb))
        def mk(t):
            rate, mlen, dur, ratio, syn, ack = t
            pk = np.maximum(rate * dur, 1.0)
            return np.column_stack([np.log10(rate), np.log10(rate * mlen), mlen, np.log10(ratio),
                                    np.log10(dur), np.log10(pk), syn, ack]).astype(np.float32), rate
        Xb, rbate = mk(rb); Xa, rate_a = mk(ra)
        X = np.concatenate([Xb, Xa]); y = np.concatenate([np.zeros(n_per_class, int), np.ones(n_per_class, int)])
        rate = np.concatenate([rbate, rate_a])
        names = ["log_rate_pps", "log_byte_rate", "mean_pkt_len", "log_fwd_bwd_ratio", "log_duration_s",
                 "log_total_pkts", "syn_flags", "ack_flags"]
        return cls._from_arrays(X, y, rate, names, "synthetic", seed, {"warning": "SYNTHETIC STAND-IN - tests only"})

    # ------------------------------------------------------------------ scoring
    def _sample(self, cls_id, rates, rng):
        pr = self.rate[cls_id]
        n = len(pr)
        pos = np.searchsorted(pr, rates)
        off = rng.integers(-self.window, self.window + 1, size=len(rates))
        idx = np.clip(pos + off, 0, n - 1)
        return self.score[cls_id][idx]

    def score_flows(self, flow_rate, flow_label, rng, evasion_rho=0.0):
        """Detector scores for the flows of one interval. flow_label: 0 benign / 1 attack.
        Draws from `rng` in a fixed order so every system sees the identical scores for a given seed."""
        flow_rate = np.asarray(flow_rate, dtype=float)
        flow_label = np.asarray(flow_label, dtype=int)
        n = len(flow_rate)
        out = np.empty(n, dtype=np.float32)
        use_benign = flow_label == 0
        if evasion_rho > 0.0:
            ev = (flow_label == 1) & (rng.random(n) < evasion_rho)
            use_benign = use_benign | ev
        if use_benign.any():
            out[use_benign] = self._sample(0, flow_rate[use_benign], rng)
        if (~use_benign).any():
            out[~use_benign] = self._sample(1, flow_rate[~use_benign], rng)
        return out

    # ------------------------------------------------------------------ persistence
    def save(self, directory):
        os.makedirs(directory, exist_ok=True)
        np.savez_compressed(os.path.join(directory, "flow_pool_arrays.npz"),
                            rate0=self.rate[0], rate1=self.rate[1], score0=self.score[0], score1=self.score[1])
        with open(os.path.join(directory, "flow_pool_meta.json"), "w") as f:
            json.dump(self.meta, f, indent=2, default=float)
        if self.model is not None:
            self.model.save_model(os.path.join(directory, "flow_detector.json"))

    @classmethod
    def load(cls, directory):
        z = np.load(os.path.join(directory, "flow_pool_arrays.npz"))
        pool = cls()
        pool.rate = {0: z["rate0"], 1: z["rate1"]}
        pool.score = {0: z["score0"], 1: z["score1"]}
        with open(os.path.join(directory, "flow_pool_meta.json")) as f:
            pool.meta = json.load(f)
        pool.feature_names = pool.meta.get("features", [])
        pool.window = max(3, int(0.002 * min(len(pool.rate[0]), len(pool.rate[1]))))
        mp = os.path.join(directory, "flow_detector.json")
        if os.path.exists(mp):
            import xgboost as xgb
            pool.model = xgb.XGBClassifier(); pool.model.load_model(mp)
        return pool

    def offline_report(self):
        keys = ["source", "n_train", "n_test", "n_test_benign", "n_test_attack", "offline_flow_accuracy",
                "offline_precision", "offline_recall", "offline_fpr", "offline_auc", "split"]
        return {k: self.meta.get(k) for k in keys}


def make_mock_cicids_csvs(directory, n_benign=6000, n_attack=6000, seed=0):
    """Write two CICIDS2017-SCHEMA mock files (with the real leading-space column names) for loader tests."""
    import pandas as pd
    os.makedirs(directory, exist_ok=True)
    rng = np.random.default_rng(seed)

    def frame(n, attack):
        dur = (np.exp(rng.normal(np.log(2e6 if not attack else 5e4), 1.3, n))).astype(np.int64) + 2000
        fp = rng.poisson(8 if not attack else 4, n) + 1
        bp = rng.poisson(6 if not attack else 0, n)
        flen = (fp * rng.normal(300 if not attack else 60, 80, n).clip(20, 1500)).astype(np.int64)
        blen = (bp * rng.normal(400, 120, n).clip(20, 1500)).astype(np.int64)
        d = {
            " Flow Duration": dur, " Total Fwd Packets": fp, " Total Backward Packets": bp,
            "Total Length of Fwd Packets": flen, " Total Length of Bwd Packets": blen,
            " Packet Length Std": rng.normal(100 if not attack else 30, 30, n).clip(0),
            "Flow IAT Mean": dur / (fp + bp + 1.0), " Flow IAT Std": dur / (fp + bp + 1.0) * rng.random(n),
            " SYN Flag Count": rng.binomial(1, 0.1 if not attack else 0.6, n),
            " ACK Flag Count": rng.binomial(1, 0.8 if not attack else 0.3, n),
            " PSH Flag Count": rng.binomial(1, 0.4 if not attack else 0.1, n),
            "FIN Flag Count": rng.binomial(1, 0.3 if not attack else 0.1, n),
            "Init_Win_bytes_forward": rng.integers(0, 65535, n), " Init_Win_bytes_backward": rng.integers(0, 65535, n),
            " Label": ["DDoS" if attack else "BENIGN"] * n,
        }
        return pd.DataFrame(d)

    mon = frame(n_benign, False)
    fri = pd.concat([frame(n_benign // 3, False), frame(n_attack, True)], ignore_index=True)
    mon.to_csv(os.path.join(directory, "Monday-WorkingHours.pcap_ISCX.csv"), index=False)
    fri.to_csv(os.path.join(directory, "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"), index=False)
    return directory


if __name__ == "__main__":
    p = FlowPool.synthetic(n_per_class=5000)
    print(p.offline_report())
