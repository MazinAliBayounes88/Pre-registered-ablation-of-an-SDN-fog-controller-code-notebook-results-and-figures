# Figures 7-11. exec(figpre) first.
SCALES = [50, 100, 200, 400]
RAMP = ["#9CC9E6", "#3A8FC7", "#0B4F82"]

# ------------------------------------------------------------------------------------------------ Figure 7: security
h1 = pd.read_csv(DATA + "/H1_table.csv"); bb = h1[h1.metric == "benign_block_rate"]
ts = pd.read_csv(DATA + "/tau_summary.csv"); td = ts[ts.scenario == "ddos"]
fig = plt.figure(figsize=(7.0, 2.9))
gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 0.85], wspace=0.45, left=0.09, right=0.995, top=0.87, bottom=0.27)
ax1, ax2, ax3 = [fig.add_subplot(gs[i]) for i in range(3)]
rng = np.random.default_rng(3)
FLOOR = 3e-9
for i, sc in enumerate(SCN):
    g = bb[bb.scenario == sc]
    for off, col, vals, lab in [(0, ORANGE, g.mean_a.values, "uniform-70"), (1, BLUE_DARK, g.mean_b.values, "flow-level")]:
        x = 3 * i + off + rng.uniform(-0.12, 0.12, len(vals))
        v = np.where(vals <= 0, FLOOR, vals)
        ax1.scatter(x, v, s=16, color=col, zorder=3, facecolors=np.where(vals <= 0, "white", col), edgecolors=col, linewidths=0.9)
        ax1.plot([3 * i + off - 0.3, 3 * i + off + 0.3], [np.median(v)] * 2, color=INK, lw=1.2, zorder=4)
ax1.set_yscale("log"); ax1.set_ylim(1e-9, 3)
ax1.set_xticks([0.5, 3.5, 6.5]); ax1.set_xticklabels([SCN_LAB[s] for s in SCN]); ax1.set_xlim(-0.6, 7.6)
ax1.set_ylabel("benign traffic blocked (fraction)")
ax1.scatter([], [], s=16, color=ORANGE, label="uniform-70"); ax1.scatter([], [], s=16, color=BLUE_DARK, label="flow-level")
ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=7, handletextpad=0.2, columnspacing=1.0)
ax1.set_title("selective vs uniform mitigation", loc="left"); panel_letter(ax1, "a", dx=-0.32)

taus = sorted(td.flow_tau.unique())
for r, c in zip(sorted(td.evasion_rho.unique()), RAMP):
    g = td[td.evasion_rho == r].sort_values("flow_tau")
    ax2.plot(g.flow_tau, g.attack_pass_rate * 100, "-o", color=c, ms=3.5, lw=1.4)
    ax2.text(0.93, g.attack_pass_rate.iloc[-1] * 100, f"rho {r:g}", color=c if r > 0 else "#2A6F9E", fontsize=7, va="center", ha="left", clip_on=False)
from matplotlib.ticker import ScalarFormatter, NullFormatter
ax2.set_yscale("log"); ax2.set_yticks([1, 2, 5, 10, 20, 30]); ax2.yaxis.set_major_formatter(ScalarFormatter()); ax2.yaxis.set_minor_formatter(NullFormatter()); ax2.set_ylim(0.9, 40)
ax2.set_xlim(0.05, 0.93); ax2.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
ax2.set_xlabel("detection threshold tau"); ax2.set_ylabel("attack traffic admitted (%)")
ax2.set_title("threshold vs evasion", loc="left"); panel_letter(ax2, "b", dx=-0.27)

rr = sorted(td.evasion_rho.unique())
g5 = td[td.flow_tau == 0.5].sort_values("evasion_rho")
en = g5.energy_joules.values / g5.energy_joules.values[0]; ed = g5.edp_pw.values / g5.edp_pw.values[0]
xx = np.arange(3); w = 0.38
ax3.bar(xx - w / 2, en, w, color=GREY, label="energy"); ax3.bar(xx + w / 2, ed, w, color=ORANGE, label="EDP")
for i in range(3):
    ax3.text(i - w / 2, en[i] + 0.12, f"{en[i]:.1f}", ha="center", fontsize=7)
    ax3.text(i + w / 2, ed[i] + 0.12, f"{ed[i]:.1f}", ha="center", fontsize=7)
ax3.set_xticks(xx); ax3.set_xticklabels([f"{r:g}" for r in rr]); ax3.set_xlabel("evasion rate rho"); ax3.set_ylabel("relative to rho = 0")
ax3.set_ylim(0, 8); ax3.legend(loc="upper left", fontsize=7, handlelength=1.0)
ax3.set_title("cost of evasion", loc="left"); panel_letter(ax3, "c", dx=-0.3)
save_check(fig, "fig07_security", 7.2)

# ------------------------------------------------------------------------------------------------ Figure 8: forecasting
win = pd.read_csv(DATA + "/h6_windows.csv")
piv = win.pivot(index="window_id", columns="forecaster", values="mape"); day = win.drop_duplicates("window_id").set_index("window_id").day
fs = pd.read_csv(DATA + "/forecast_summary.csv").set_index("traffic")
fig = plt.figure(figsize=(7.0, 2.9))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.1], wspace=0.35, left=0.08, right=0.99, top=0.87, bottom=0.2)
ax1 = fig.add_subplot(gs[0]); ax2 = fig.add_subplot(gs[1])
for wid in piv.index:
    c = BLUE_DARK if day[wid] == "Thursday" else ORANGE
    ax1.plot([0, 1], [piv.loc[wid, "LSTM"], piv.loc[wid, "moving average (10)"]], "-o", color=c, ms=3, lw=0.8, alpha=0.75)
med = piv[["LSTM", "moving average (10)"]].median()
ax1.plot([0, 1], med.values, "-D", color=INK, ms=5, lw=2.0, zorder=5)
ax1.text(-0.15, med["LSTM"], f"median {med['LSTM']:.0f}", ha="right", va="center", fontsize=7)
ax1.text(1.12, med["moving average (10)"], f"median {med['moving average (10)']:.0f}", ha="left", va="center", fontsize=7)
from matplotlib.ticker import ScalarFormatter, NullFormatter
ax1.set_yscale("log"); ax1.set_yticks([100, 200, 400, 800]); ax1.yaxis.set_major_formatter(ScalarFormatter()); ax1.yaxis.set_minor_formatter(NullFormatter()); ax1.set_xlim(-1.35, 3.1); ax1.set_xticks([0, 1]); ax1.set_xticklabels(["LSTM", "MA(10)"])
ax1.set_ylabel("next-step MAPE per window (%)")
ax1.text(0.99, 0.5, "LSTM worse\nin 16 of 16\nwindows", transform=ax1.transAxes, ha="right", va="center", fontsize=7, color=INK)
ax1.plot([], [], "-o", color=BLUE_DARK, ms=3, lw=0.8, label="Thursday window"); ax1.plot([], [], "-o", color=ORANGE, ms=3, lw=0.8, label="Friday window")
ax1.legend(loc="upper right", fontsize=7, handlelength=1.4, bbox_to_anchor=(1.0, 1.0))
ax1.set_title("held-out real windows (H6, n = 16)", loc="left"); panel_letter(ax1, "a", dx=-0.22)

cats = ["iid", "temporal", "real"]; lstm_col = {"iid": "LSTM (iid-trained)", "temporal": "LSTM (temporal-trained)", "real": "LSTM (real-trained)"}
for k, (nm, col, mk, getter) in enumerate([("LSTM, matched training", COL["S5"], "D", lambda t: fs.loc[t, lstm_col[t]]),
                                           ("MA(10)", COL["S7"], "P", lambda t: fs.loc[t, "moving average (10)"]),
                                           ("persistence", GREY, "o", lambda t: fs.loc[t, "persistence"])]):
    ax2.scatter(np.arange(3) + (k - 1) * 0.2, [getter(t) for t in cats], s=34, color=col, marker=mk, label=nm, zorder=3)
ax2.set_yscale("log"); ax2.set_xticks(range(3)); ax2.set_xticklabels(["synthetic iid", "synthetic AR", "replayed real"])
ax2.set_xlim(-0.5, 2.5); ax2.set_ylabel("mean MAPE (%)"); ax2.set_ylim(10, 600)
ax2.legend(loc="upper left", fontsize=7, handletextpad=0.2)
ax2.set_title("descriptive benchmark, admitted-load series", loc="left"); panel_letter(ax2, "b", dx=-0.17)
save_check(fig, "fig08_forecast", 7.2)

# ------------------------------------------------------------------------------------------------ Figure 9: H3 / H3b
def load_h(nm):
    h = pd.read_csv(f"{SNAP}/analysis_v9/{nm}_table.csv")
    for c_ in ["mean_diff_b_minus_a", "ci95_low", "ci95_high"]: h["r_" + c_] = 100 * h[c_] / h["mean_a"]
    return h
fig, axes = plt.subplots(1, 2, figsize=(7.1, 4.3), sharey=True)
fig.subplots_adjust(left=0.2, right=0.985, top=0.9, bottom=0.17, wspace=0.08)
cells = [(sc, n) for sc in SCN for n in SCALES]
for ax, nm, ttl, let in zip(axes, ["H3", "H3b"], ["synthetic AR traffic (30 seeds per cell)", "replayed real traffic (16 windows per cell)"], "ab"):
    h = load_h(nm)
    for k, (cmp_, col) in enumerate([("S5 vs S7", COL["S7"]), ("S5 vs S4", COL["S4"])]):
        g = h[h.cmp == cmp_]
        for i, (sc, n) in enumerate(cells):
            r = g[(g.scenario == sc) & (g.num_devices == n)].iloc[0]
            y = 11 - i + (0.17 if k == 0 else -0.17)
            sig = r.p_t_holm < 0.05
            lo, hi, m = max(r.r_ci95_low, -110), min(r.r_ci95_high, 135), np.clip(r.r_mean_diff_b_minus_a, -110, 135)
            ax.plot([lo, hi], [y, y], color=col, lw=1.0, zorder=2)
            ax.plot(m, y, "o", ms=4.5, mfc=(col if sig else "white"), mec=col, mew=1.0, zorder=3)
    ax.axvline(0, color=INK, lw=0.7)
    ax.set_xlim(-115, 140); ax.set_ylim(-0.7, 11.7)
    ax.set_xlabel("S5 EDP relative to comparator (%)")
    ax.set_title(ttl, loc="left", fontsize=8); panel_letter(ax, let, dx=-0.08 if let == "b" else -0.05)
    ax.text(-110, 11.55, "S5 better", fontsize=7, color=GREY, ha="left", va="center"); ax.text(138, 11.55, "S5 worse", fontsize=7, color=GREY, ha="right", va="center")
axes[0].set_yticks(range(12)); axes[0].set_yticklabels([f"{SCN_LAB[sc]}, {n}" for sc, n in cells][::-1], fontsize=7)
hs = [plt.Line2D([0], [0], color=COL["S7"], marker="o", ms=4.5, lw=1.0, label="S5 vs S7 (MA)"), plt.Line2D([0], [0], color=COL["S4"], marker="o", ms=4.5, lw=1.0, label="S5 vs S4 (no forecast)"),
      plt.Line2D([0], [0], color=GREY, marker="o", ms=4.5, lw=0, mfc=GREY, label="Holm p < 0.05"), plt.Line2D([0], [0], color=GREY, marker="o", ms=4.5, lw=0, mfc="white", label="not significant")]
fig.legend(handles=hs, loc="lower center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.55, 0.0), columnspacing=1.2, handletextpad=0.3)
save_check(fig, "fig09_predictive", 7.2)

# ------------------------------------------------------------------------------------------------ Figure 10: PPO analysis
h2 = pd.read_csv(DATA + "/H2_table.csv"); h4 = pd.read_csv(DATA + "/H4_table.csv"); dq = pd.read_csv(DATA + "/ppo_decision_quality.csv"); av = pd.read_csv(DATA + "/agent_variance_summary.csv")
fig = plt.figure(figsize=(7.0, 5.0))
gs = fig.add_gridspec(2, 2, hspace=0.62, wspace=0.42, left=0.1, right=0.99, top=0.93, bottom=0.12)
a1, a2, a3, a4 = [fig.add_subplot(gs[i // 2, i % 2]) for i in range(4)]
sets = ["held-out admitted loads (simulator)", "uniform loads 1-130 % of fleet capacity"]
for k, (ag, col) in enumerate([("PPO aware (S4)", COL["S4"]), ("PPO blind (S4b)", COL["S4b"])]):
    vals = [dq[(dq.agent == ag) & (dq.loads == s)].exact_match.iloc[0] for s in sets]
    a1.bar(np.arange(2) + (k - 0.5) * 0.36, vals, 0.36, color=col, label=ag.replace("PPO ", "").replace(" (S4)", "").replace(" (S4b)", "") + " PPO")
    for i, t in enumerate(vals): a1.text(i + (k - 0.5) * 0.36, t + 0.02, f"{t:.2f}", ha="center", fontsize=7)
a1.set_xticks([0, 1]); a1.set_xticklabels(["admitted loads\n(n = 3,000)", "uniform loads\n(n = 5,000)"]); a1.set_ylim(0, 1.25); a1.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
a1.set_ylabel("exact match with brute-force n*"); a1.legend(loc="upper right", fontsize=7, handlelength=1.0, bbox_to_anchor=(1.0, 1.04))
a1.set_title("PPO decision quality", loc="left"); panel_letter(a1, "a", dx=-0.24)

cells = [(sc, n) for sc in SCN for n in SCALES]
for i, (sc, n) in enumerate(cells):
    r = h2[(h2.scenario == sc) & (h2.num_devices == n)].iloc[0]
    m = -100 * r.mean_diff_b_minus_a / r.mean_a; lo = -100 * r.ci95_high / r.mean_a; hi = -100 * r.ci95_low / r.mean_a
    sig = (r.p_t_holm < 0.05) if r.p_t_holm == r.p_t_holm else False
    y = 11 - i
    a2.plot([lo, hi], [y, y], color=COL["S4"], lw=1.0); a2.plot(m, y, "o", ms=4.5, mfc=(COL["S4"] if sig else "white"), mec=COL["S4"], mew=1.0, zorder=3)
a2.axvline(0, color=INK, lw=0.7); a2.set_yticks(range(12)); a2.set_yticklabels([f"{SCN_LAB[sc][:6] if sc != 'critical_health' else 'crit.'}, {n}" for sc, n in cells][::-1], fontsize=7)
a2.set_xlabel("aware vs blind EDP (%)"); a2.set_xlim(-12, 12)
a2.text(-11.5, 11.9, "aware better", fontsize=7, color=GREY, ha="left"); a2.text(11.5, 11.9, "worse", fontsize=7, color=GREY, ha="right"); a2.set_ylim(-0.7, 12.4)
a2.set_title("threat input (H2)", loc="left"); panel_letter(a2, "b", dx=-0.3)

for i, sc in enumerate(SCN):
    r = h4[h4.scenario == sc].iloc[0]
    a3.plot([r.ci95_low, r.ci95_high], [2 - i, 2 - i], color=COL["S6"], lw=1.4); a3.plot(r.median_ratio_S4_over_S6, 2 - i, "o", color=COL["S6"], ms=5)
    a3.text(1.0215, 2 - i, f"{r.median_ratio_S4_over_S6:.4f}", fontsize=7, va="center", ha="left")
a3.axvspan(0.98, 1.02, color=LIGHT, lw=0); a3.axvline(1.0, color=INK, lw=0.7)
a3.set_yticks([2, 1, 0]); a3.set_yticklabels([SCN_LAB[s] for s in SCN]); a3.set_xlim(0.97, 1.045); a3.set_ylim(-0.6, 2.6)
a3.set_xticks([0.98, 1.0, 1.02]); a3.set_xlabel("median EDP ratio S4 / S6"); a3.text(1.0, 2.5, "equivalence band", fontsize=7, color=GREY, ha="center", va="center")
a3.set_title("PPO vs closed form (H4)", loc="left"); panel_letter(a3, "c", dx=-0.3)

xl = []
for j, (sysn, col, mk) in enumerate([("system4_xgboost_ppo", COL["S4"], "o"), ("system4b_xgboost_ppo_blind", COL["S4b"], "s")]):
    g = av[av.system == sysn]
    for i, (n, sc) in enumerate([(n, sc) for n in (100, 400) for sc in SCN]):
        v = g[(g.num_devices == n) & (g.scenario == sc)].cv_between_agents.iloc[0]
        a4.scatter(i + (j - 0.5) * 0.25, v, s=30, color=col, marker=mk, zorder=3)
a4.set_xticks(range(6)); a4.set_xticklabels(["normal", "crit.", "DDoS"] * 2, fontsize=7)
a4.text(1, -0.3, "100 devices", ha="center", fontsize=7, transform=a4.get_xaxis_transform()); a4.text(4, -0.3, "400 devices", ha="center", fontsize=7, transform=a4.get_xaxis_transform())
a4.set_ylabel("EDP variation between\n5 trained agents (CV)"); a4.set_xlim(-0.5, 5.5); a4.set_ylim(-0.05, 1.15)
a4.scatter([], [], s=30, color=COL["S4"], label="aware"); a4.scatter([], [], s=30, color=COL["S4b"], marker="s", label="blind"); a4.legend(loc="upper right", fontsize=7, handletextpad=0.1)
a4.set_title("training-seed sensitivity", loc="left"); panel_letter(a4, "d", dx=-0.24)
save_check(fig, "fig10_ppo", 7.2)

# ------------------------------------------------------------------------------------------------ Figure 11: sensitivity
W = N["wake"]; es = pd.read_csv(DATA + "/energy_sensitivity.csv"); es["S"] = es.system.map(lambda x: "S" + re.match(r"system(\d+b?)", x).group(1))
fig = plt.figure(figsize=(7.0, 2.9))
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 0.85, 1.0], wspace=0.5, left=0.075, right=0.985, top=0.87, bottom=0.22)
a1, a2, a3 = [fig.add_subplot(gs[i]) for i in range(3)]
for s in ["S4", "S6", "S5", "S7"]:
    y = [W["saving_vs_S1_pct"][s][k] for k in ["0", "7.5", "15"]]
    a1.plot(range(3), y, color=COL[s], marker=MK[s], ms=4.5, lw=1.3, ls=LS[s])
a1.set_xticks(range(3)); a1.set_xticklabels(["0", "7.5", "15"]); a1.set_xlim(-0.2, 2.9); a1.set_xlabel("wake energy per transition (J)"); a1.set_ylabel("energy change vs S1 (%)")
a1.set_ylim(-35, -22)
for s, dy in [("S4", 0), ("S6", 0.0), ("S5", 0.5), ("S7", -0.5)]:
    a1.text(2.1, W["saving_vs_S1_pct"][s]["15"] + dy, s, color=COL[s], fontsize=7, va="center")
a1.set_title("savings under wake cost", loc="left"); panel_letter(a1, "a", dx=-0.25)

ev = [W["mean_wake_events_per_run"][s] for s in ["S4", "S6", "S5", "S7"]]
a2.bar(range(4), ev, color=[COL[s] for s in ["S4", "S6", "S5", "S7"]], width=0.6)
for i, t in enumerate(ev): a2.text(i, t + 5, f"{t:.0f}", ha="center", fontsize=7)
a2.set_xticks(range(4)); a2.set_xticklabels(["S4", "S6", "S5", "S7"]); a2.set_ylabel("wake events per 900 s run"); a2.set_ylim(0, 215)
a2.set_title("switching activity", loc="left"); panel_letter(a2, "b", dx=-0.3)

cfgs = ["LOW", "BASELINE", "HIGH"]
for s in ["S1", "S2", "S3", "S4", "S5"]:
    y = [es[(es.config == c_) & (es.S == s)].mean_energy_joules.iloc[0] / 1000 for c_ in cfgs]
    a3.plot(range(3), y, color=COL[s], marker=MK[s], ms=4.5, lw=1.3, ls=LS[s])
    rk = int(es[(es.config == "BASELINE") & (es.S == s)]["rank"].iloc[0])
    a3.text(2.12, y[-1] + {"S4": 1.0, "S5": -1.1}.get(s, 0.0), f"{s} (rank {rk})", color=COL[s], fontsize=7, va="center")
a3.set_xticks(range(3)); a3.set_xticklabels(["low", "baseline", "high"]); a3.set_xlim(-0.2, 3.3)
a3.set_xlabel("power-model setting"); a3.set_ylabel("mean energy per run (kJ)")
a3.set_title("ranking under power settings", loc="left"); panel_letter(a3, "c", dx=-0.25)
save_check(fig, "fig11_sensitivity", 7.2)
