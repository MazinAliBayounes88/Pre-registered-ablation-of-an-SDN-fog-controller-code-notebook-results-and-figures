"""
standalone_eval_v9.py  (v9)
===========================
The "paper numbers" that are not hypothesis tests, recomputed inside the same notebook so that v9 holds every
result the paper reports:

  1. xgb_standalone      XGBoost on the full numeric CICIDS2017 feature set, two splits:
                           A  random stratified 80/20 (comparable with the literature and with the v7 paper number)
                           B  leave-days-out: train Mon-Wed, test Thu-Fri (attack families unseen at training)
  2. lstm_forecast_eval  LSTM next-step forecasting of the REAL benign-load series (train days -> held-out test days)
                         against persistence / moving average (10) / running mean, MAPE per test window, plus the
                         "high-load" classification view (accuracy/precision/recall/F1) used in the v7 paper.
  3. ppo_decision_quality  exact match / within-one-node / normalised regret of the trained PPO against the brute-force
                         optimum of its own reward, on uniform loads (as in the v7 paper) and on held-out admitted loads.

Nothing here is tuned after seeing results: the settings are fixed in V9_PREREG.md.
"""
import os
import glob
import numpy as np
import pandas as pd
from scipy import stats

import real_series as rs

ID_COLUMNS = {"flow id", "source ip", "destination ip", "source port", "timestamp", "label", "simillarhttp", "similarhttp"}
XGB_PARAMS = dict(n_estimators=150, max_depth=6, learning_rate=0.1, subsample=1.0, tree_method="hist", n_jobs=-1,
                  random_state=20001, eval_metric="logloss")


# =============================================================================================== 1. XGBoost standalone
def _day_of(path):
    m = rs._DAY_RE.match(os.path.basename(path))
    return m.group(1).capitalize() if m else None


def load_all_flows(raw_dir, max_rows_per_file=None, seed=0):
    """All CICIDS2017 CSVs under raw_dir -> (X float32, y {0,1}, day array, feature names). Duplicated files for the same
    day name (MachineLearningCSV + TrafficLabelling in one tree) are NOT mixed: the TrafficLabelling copy wins."""
    paths = sorted(glob.glob(os.path.join(raw_dir, "**", "*.csv"), recursive=True))
    paths = [p for p in paths if _day_of(p)]
    by_name = {}
    for p in paths:
        key = os.path.basename(p).lower()
        by_name.setdefault(key, []).append(p)
    chosen = []
    for key, ps in by_name.items():
        tl = [p for p in ps if "trafficlabelling" in p.lower() or "generatedlabelledflows" in p.lower()]
        chosen.append(tl[0] if tl else ps[0])
    if not chosen:
        raise FileNotFoundError(f"no CICIDS2017 day CSVs under {raw_dir}")
    rng = np.random.default_rng(seed)
    Xs, ys, days, names = [], [], [], None
    for p in sorted(chosen):
        df = pd.read_csv(p, encoding="latin-1", low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        lab = df["Label"].astype(str).str.strip().str.upper()
        feats = [c for c in df.columns if c.lower() not in ID_COLUMNS]
        num = df[feats].apply(pd.to_numeric, errors="coerce")
        num = num.replace([np.inf, -np.inf], np.nan)
        keep = [c for c in num.columns if num[c].notna().any()]
        num = num[keep]
        if names is None:
            names = keep
        else:
            num = num.reindex(columns=names)
        y = (lab != "BENIGN").astype(np.int8).to_numpy()
        if max_rows_per_file is not None and len(num) > max_rows_per_file:
            idx = np.sort(rng.choice(len(num), size=max_rows_per_file, replace=False))
            num, y = num.iloc[idx], y[idx]
        Xs.append(num.fillna(0.0).to_numpy(dtype=np.float32)); ys.append(y); days += [_day_of(p)] * len(y)
        del df
    return np.vstack(Xs), np.concatenate(ys), np.array(days), names


def _metrics(y, pred, proba):
    from sklearn.metrics import roc_auc_score
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan"); rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) and prec == prec and rec == rec else float("nan")
    auc = float(roc_auc_score(y, proba)) if 0 < y.sum() < len(y) else float("nan")
    return {"accuracy": (tp + tn) / max(len(y), 1), "precision": prec, "recall": rec, "f1": f1,
            "fpr": fp / (fp + tn) if fp + tn else float("nan"), "auc": auc, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "n_test": int(len(y)), "n_test_attack": int(y.sum())}


def xgb_standalone(raw_dir, max_rows_per_file=None, params=None):
    from xgboost import XGBClassifier
    from sklearn.model_selection import train_test_split
    X, y, day, names = load_all_flows(raw_dir, max_rows_per_file)
    p = dict(XGB_PARAMS); p.update(params or {})
    rows = []
    # A. random stratified 80/20
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=p["random_state"])
    m = XGBClassifier(**p).fit(Xtr, ytr)
    rows.append({"split": "A random stratified 80/20", **_metrics(yte, m.predict(Xte), m.predict_proba(Xte)[:, 1]),
                 "n_train": int(len(ytr)), "n_features": len(names)})
    # B. leave-days-out (train Mon-Wed, test Thu-Fri)
    tr = np.isin(day, rs.TRAIN_DAYS); te = np.isin(day, rs.TEST_DAYS)
    if tr.any() and te.any() and y[tr].sum() > 0 and y[te].sum() > 0:
        m2 = XGBClassifier(**p).fit(X[tr], y[tr])
        rows.append({"split": "B train Mon-Wed / test Thu-Fri (unseen attack families)",
                     **_metrics(y[te], m2.predict(X[te]), m2.predict_proba(X[te])[:, 1]),
                     "n_train": int(tr.sum()), "n_features": len(names)})
    imp = pd.Series(m.feature_importances_, index=names).sort_values(ascending=False)
    return pd.DataFrame(rows), imp


# =============================================================================================== 2. LSTM forecasting
def _mape(pred, tgt):
    ok = tgt > 0
    return float(np.mean(np.abs(pred[ok] - tgt[ok]) / tgt[ok]) * 100.0)


def _rmse(pred, tgt):
    return float(np.sqrt(np.mean((pred - tgt) ** 2)))


def train_real_lstm(bank, epochs=20, window=10, seed_tf=20001):
    """LSTM trained on the concatenated TRAIN-day windows (mean-1 multipliers). Returns (predictor, diagnostics)."""
    import tensorflow as tf
    from lstm_predictor import LoadPredictor
    tf.keras.utils.set_random_seed(seed_tf)
    series = np.concatenate([w["mult"] for w in bank.windows("train", bank.n_real)])
    lp = LoadPredictor(window_size=window)
    diag = lp.train(list(series), epochs=epochs, verbose=0)
    return lp, diag


def lstm_forecast_eval(bank, lp, window=10, high_q=0.8):
    """Per held-out test window: MAPE/RMSE of next-step forecasts. Returns (per-window table, summary, H6 test)."""
    train_series = np.concatenate([w["mult"] for w in bank.windows("train", bank.n_real)])
    thr = float(np.quantile(train_series, high_q))                    # "high load" = above the train-set 80th percentile
    rows, cls = [], {"LSTM": [], "persistence": [], "moving average (10)": []}
    truth_all = []
    for wi, w in enumerate(bank.windows("test", bank.n_real)):
        x = w["mult"]; T = len(x)
        idx = np.arange(window, T - 1)
        if len(idx) < 3:
            continue
        tgt = x[idx + 1]
        cums = np.cumsum(x)
        preds = {"persistence": x[idx],
                 "moving average (10)": np.array([x[i - window + 1:i + 1].mean() for i in idx]),
                 "running mean": cums[idx] / (idx + 1),
                 "LSTM": np.array([lp.predict_next(list(x[max(0, i - window + 1):i + 1])) for i in idx])}
        for name, pr in preds.items():
            rows.append({"window_id": wi, "day": w["day"], "forecaster": name, "mape": _mape(pr, tgt), "rmse": _rmse(pr, tgt)})
        truth_all.append(tgt > thr)
        for name in cls:
            cls[name].append(preds[name] > thr)
    tab = pd.DataFrame(rows)
    truth = np.concatenate(truth_all)
    crow = []
    for name, lst in cls.items():
        p = np.concatenate(lst)
        tp = int((p & truth).sum()); fp = int((p & ~truth).sum()); fn = int((~p & truth).sum()); tn = int((~p & ~truth).sum())
        prec = tp / (tp + fp) if tp + fp else float("nan"); rec = tp / (tp + fn) if tp + fn else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) and prec == prec and rec == rec else float("nan")
        crow.append({"forecaster": name, "accuracy": (tp + tn) / len(truth), "precision": prec, "recall": rec, "f1": f1,
                     "high_load_share": float(truth.mean()), "threshold_mult": thr})
    summary = tab.groupby("forecaster")[["mape", "rmse"]].agg(["mean", "median"]).round(3)
    piv = tab.pivot(index="window_id", columns="forecaster", values="mape")
    d = (piv["LSTM"] - piv["moving average (10)"]).dropna()
    if len(d) >= 5 and np.any(d != 0):
        w_p = float(stats.wilcoxon(d).pvalue); t_p = float(stats.ttest_rel(piv.loc[d.index, "LSTM"], piv.loc[d.index, "moving average (10)"]).pvalue)
    else:
        w_p = t_p = float("nan")
    h6 = {"n_windows": int(len(d)), "median_mape_lstm": float(piv["LSTM"].median()),
          "median_mape_ma10": float(piv["moving average (10)"].median()),
          "median_mape_persistence": float(piv["persistence"].median()),
          "median_paired_diff_lstm_minus_ma": float(d.median()) if len(d) else float("nan"),
          "p_wilcoxon": w_p, "p_ttest": t_p,
          "verdict": ("SUPPORTED" if (len(d) >= 5 and d.median() < 0 and w_p < 0.05) else "NOT SUPPORTED")}
    return tab, summary, pd.DataFrame(crow), h6


# =============================================================================================== 3. PPO decision quality
def ppo_decision_quality(agents: dict, held_out_loads=None, n_uniform=5000, seed=123, n_nodes=5, capacity=20000.0):
    """agents: {name: PPOOrchestrator}. Compares the chosen number of active nodes with the brute-force optimum of the
    SAME reward (v2: -log10 EDP). regret is normalised to [0,1] by the reward spread over the 5 actions."""
    from ppo_orchestrator import reward_value
    rng = np.random.default_rng(seed)
    cap_total = n_nodes * capacity
    sets = {"uniform loads 1-130 % of fleet capacity": rng.uniform(0.01, 1.3, size=n_uniform) * cap_total}
    if held_out_loads is not None and len(held_out_loads):
        sets["held-out admitted loads (simulator)"] = np.asarray(held_out_loads, dtype=float)
    rows = []
    for name, ag in agents.items():
        for sname, loads in sets.items():
            ex = w1 = 0; reg = []
            for L in loads:
                r = np.array([reward_value(L, n, "v2", n_nodes, capacity) for n in range(1, n_nodes + 1)])
                opt = int(np.argmax(r)) + 1
                ch = int(ag.n_active_for(float(L), 0.0))
                ex += (ch == opt); w1 += (abs(ch - opt) <= 1)
                spread = r.max() - r.min()
                reg.append(0.0 if spread <= 0 else (r.max() - r[ch - 1]) / spread)
            n = len(loads)
            rows.append({"agent": name, "loads": sname, "n": n, "exact_match": ex / n, "within_one_node": w1 / n,
                         "mean_normalised_regret": float(np.mean(reg))})
    return pd.DataFrame(rows)
