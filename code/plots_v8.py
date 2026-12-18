"""plots_v8.py -- figures for the v8 results (matplotlib; fixed system order, thin marks, log-y for EDP)."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

from analysis_v8 import SYS_LABEL, SCEN, SCALES

ORDER = ["system1_round_robin", "system2_ml_only_xgboost", "system3_rl_only_ppo", "system4_xgboost_ppo",
         "system4b_xgboost_ppo_blind", "system5_lstm_xgboost_ppo", "system6_analytic_reactive", "system7_ma_forecast_ppo"]
COL = {s: c for s, c in zip(ORDER, ["#7f7f7f", "#8c564b", "#e377c2", "#1f77b4", "#aec7e8", "#d62728", "#2ca02c", "#ff9896"])}
MK = {s: m for s, m in zip(ORDER, ["o", "s", "^", "D", "d", "v", "P", "X"])}


def _save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, name)
    fig.savefig(p, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return p


def fig_edp(main, out_dir):
    """Median edp_pw (IQR band) vs number of devices, one panel per scenario, log-y."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=False)
    for ax, scen in zip(axes, SCEN):
        for s in ORDER:
            d = main[(main["system"] == s) & (main["scenario"] == scen)]
            if d.empty:
                continue
            g = d.groupby("num_devices")["edp_pw"]
            med, lo, hi = g.median(), g.quantile(0.25), g.quantile(0.75)
            ax.plot(med.index, med.values, color=COL[s], marker=MK[s], ms=5, lw=1.4, label=SYS_LABEL[s])
            ax.fill_between(med.index, lo.values, hi.values, color=COL[s], alpha=0.10, lw=0)
        ax.set_yscale("log"); ax.set_xscale("log"); ax.set_xticks(SCALES); ax.set_xticklabels(SCALES)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(scen); ax.set_xlabel("IoT devices"); ax.grid(alpha=0.25, lw=0.5)
    axes[0].set_ylabel("EDP (packet-weighted), median and IQR over seeds")
    axes[-1].legend(fontsize=7, loc="upper left", frameon=False)
    return _save(fig, out_dir, "fig_edp_by_scenario.png")


def fig_security(main, unif, out_dir, system="system4_xgboost_ppo"):
    """H1 view: benign block rate and true attack pass rate, flow-level selective vs uniform 70 % (DDoS)."""
    rows = []
    for name, d in (("flow-level selective", main[main["system"] == system]), ("uniform 70 %", unif[unif["system"] == system])):
        d = d[d["scenario"] == "ddos"]
        for scale, g in d.groupby("num_devices"):
            rows.append({"mode": name, "num_devices": scale, "benign_block_rate": g["benign_block_rate"].mean(),
                         "attack_pass_rate": g["attack_pass_rate"].mean()})
    t = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    w = 0.38
    for ax, col, title in ((axes[0], "benign_block_rate", "benign flows blocked (lower is better)"),
                           (axes[1], "attack_pass_rate", "attack traffic passed (lower is better)")):
        for i, (name, c) in enumerate((("uniform 70 %", "#9aa5b1"), ("flow-level selective", "#1f77b4"))):
            d = t[t["mode"] == name].sort_values("num_devices")
            ax.bar(np.arange(len(d)) + (i - 0.5) * w, d[col].values, w, color=c, label=name)
            ax.set_xticks(np.arange(len(d))); ax.set_xticklabels(d["num_devices"].values)
        ax.set_title(title, fontsize=10); ax.set_xlabel("IoT devices"); ax.set_ylim(0, 1); ax.grid(axis="y", alpha=0.25, lw=0.5)
    axes[0].legend(frameon=False, fontsize=8)
    return _save(fig, out_dir, "fig_security_selectivity.png")


def fig_forecast(fc_summary, out_dir):
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    fc_summary.plot(kind="bar", ax=ax, width=0.8, edgecolor="none")
    ax.set_ylabel("MAPE of next-interval admitted load (%)"); ax.set_xlabel("traffic"); ax.grid(axis="y", alpha=0.25, lw=0.5)
    ax.legend(frameon=False, fontsize=8); plt.setp(ax.get_xticklabels(), rotation=0)
    return _save(fig, out_dir, "fig_forecast_mape.png")


def fig_pathb(summary_csv, out_dir):
    """Path B: benign loss and delay by configuration for the stress link, DDoS."""
    s = pd.read_csv(summary_csv, header=[0, 1], index_col=[0, 1, 2, 3])
    d = s.xs("ddos", level="scenario")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, key, title in ((axes[0], "benign_loss_ratio", "benign request loss"), (axes[1], "benign_mean_delay_sec", "benign one-way delay (s)")):
        for link, c in (("nominal", "#9aa5b1"), ("stress", "#d62728")):
            if link not in d.index.get_level_values("link"):
                continue
            x = d.xs(link, level="link")
            m = x[(key, "mean")]; sd = x[(key, "std")]
            labels = [f"{a}" for a, _ in m.index]
            ax.errorbar(range(len(m)), m.values, yerr=sd.values, fmt="o", color=c, capsize=3, label=link)
            ax.set_xticks(range(len(m))); ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10); ax.grid(alpha=0.25, lw=0.5)
    axes[0].legend(frameon=False, fontsize=8)
    return _save(fig, out_dir, "fig_pathb_ddos.png")
