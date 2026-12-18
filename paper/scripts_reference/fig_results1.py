# Figures 3-6. exec(figpre) first.
cm = pd.read_csv(DATA + "/main_cell_means.csv")
SCALES = [50, 100, 200, 400]

# ------------------------------------------------------------------------------------------------ Figure 3: closed form
Nn = 5; C = 20000.0; Ps, Pi, Pm = 0.5, 5.0, 15.0; a_ = Pi - Ps
def E(n, L): return n * Pi + (Nn - n) * Ps + (Pm - Pi) * L / C
def D(n, L):
    lam = L / n
    return 1.0 if lam >= C else 1.0 / (C - lam)
def EDP(n, L): return E(n, L) * D(n, L)
def brute(L): return int(np.argmin([EDP(n, L) for n in range(1, Nn + 1)])) + 1
def ncont(L):
    rho = L / C; b = Nn * Ps + (Pm - Pi) * rho
    return rho + np.sqrt(rho ** 2 + rho * b / a_)
def closed(L):
    if L > Nn * C: return 1
    rho = L / C; nc = ncont(L); lo = min(Nn, int(np.floor(rho)) + 1)
    cand = {min(Nn, max(lo, int(np.floor(nc)))), min(Nn, max(lo, int(np.ceil(nc))))}
    return min(cand, key=lambda n: EDP(n, L))
def naive(L): return min(Nn, max(1, int(np.ceil(L / C))))

rng = np.random.default_rng(7)
Ls = rng.uniform(0.01, 1.3, 2000) * Nn * C
rec = {"naive": np.mean([naive(L) == brute(L) for L in Ls]), "closed": np.mean([closed(L) == brute(L) for L in Ls])}
print("illustrative recomputation (uniform L in 1-130% of NC, n=2000):", {k: round(float(v), 4) for k, v in rec.items()})

fig = plt.figure(figsize=(6.9, 3.1))
gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.25, 0.65], wspace=0.42, left=0.07, right=0.995, top=0.88, bottom=0.34)
ax1 = fig.add_subplot(gs[0]); ax2 = fig.add_subplot(gs[1]); ax3 = fig.add_subplot(gs[2])
ns = np.arange(1, Nn + 1)
for load, c in zip([0.15, 0.35, 0.55, 0.80], [SKY, GREEN, ORANGE, PINK]):
    L = load * Nn * C
    y = np.array([EDP(n, L) for n in ns]); y = y / y.min()
    ax1.plot(ns, y, "-o", color=c, ms=3.5, lw=1.2)
    nb = brute(L)
    ax1.plot(nb, 1.0, "o", ms=8, mfc="none", mec=INK, mew=1.0)
    ax1.plot([], [], "-o", color=c, ms=3.5, lw=1.2, label=f"load {int(load * 100)}% of capacity")
ax1.set_yscale("log"); ax1.set_xticks(ns); ax1.set_xlim(0.7, 5.3)
ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2, fontsize=7, handlelength=1.4, columnspacing=0.8)
ax1.set_xlabel("active nodes n"); ax1.set_ylabel("EDP / its minimum")
ax1.set_title("EDP over n at four loads", loc="left")
panel_letter(ax1, "a")

xs = np.linspace(0.02, 1.45, 700)
Lg = xs * Nn * C
ax2.axvspan(1.0, 1.45, color=LIGHT, lw=0)
ax2.plot(xs, [brute(L) for L in Lg], color=ORANGE, lw=3.2, alpha=0.9, solid_capstyle="butt", label="brute force")
ax2.plot(xs, [closed(L) for L in Lg], color=INK, lw=1.1, label="refined closed form")
ax2.plot(xs, [naive(L) for L in Lg], color=GREY, lw=1.0, ls=":", label="ceil(L/C)")
xc = xs[xs <= 1.0]
yc = np.array([ncont(L) for L in xc * Nn * C]); yc[yc > 5.5] = np.nan
ax2.plot(xc, yc, color=BLUE_DARK, lw=1.0, ls="--", label="continuous optimum")
ax2.set_ylim(0.6, 5.7); ax2.set_yticks(ns)
ax2.set_xlabel("offered load / fleet capacity"); ax2.set_ylabel("active nodes n*")
ax2.text(1.23, 3.0, "all configs\noverloaded:\nn* = 1", ha="center", fontsize=7, color=GREY, va="center")
ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2, fontsize=7, handlelength=1.8, columnspacing=0.8)
ax2.set_title("optimal n as a function of load", loc="left")
panel_letter(ax2, "b")

v = [N["bound"]["naive closed form"]["match"] * 100, N["bound"]["refined closed form"]["match"] * 100]
ax3.bar([0, 1], v, color=[GREY, GREEN], width=0.62)
for i, t in enumerate(v):
    ax3.text(i, t + 2, f"{t:.1f}%" if i == 0 else f"{t:.2f}%", ha="center", fontsize=8, weight="bold")
ax3.set_xticks([0, 1]); ax3.set_xticklabels(["ceil(L/C)", "refined"]); ax3.set_ylim(0, 118); ax3.set_ylabel("agreement with brute force (%)")
ax3.set_title("2,000 sampled loads", loc="left")
panel_letter(ax3, "c")
save_check(fig, "fig03_closed_form", 7.2)

# ------------------------------------------------------------------------------------------------ Figure 4: energy
h5 = pd.read_csv(DATA + "/H5_table.csv")
fig = plt.figure(figsize=(6.8, 5.1))
gs = fig.add_gridspec(2, 2, hspace=0.62, wspace=0.32, left=0.1, right=0.995, top=0.92, bottom=0.16)
axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0])]
axh = fig.add_subplot(gs[1, 1])
pe = cm.pivot_table(index=["scenario", "num_devices"], columns="S", values="energy_joules")
for ax, sc, let in zip(axs, SCN, "abc"):
    for s in ["S2", "S3", "S4", "S5", "S6"]:
        y = [(pe.loc[(sc, n), s] / pe.loc[(sc, n), "S1"] - 1) * 100 for n in SCALES]
        ax.plot(range(4), y, color=COL[s], marker=MK[s], ms=4, lw=1.2, ls=LS[s])
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xticks(range(4)); ax.set_xticklabels(SCALES); ax.set_xlim(-0.2, 3.2); ax.set_ylim(-70, 6)
    ax.set_xlabel("IoT devices"); ax.set_ylabel("energy change vs S1 (%)")
    ax.set_title(SCN_LAB[sc], loc="left"); panel_letter(ax, let, dx=-0.27)
H = np.full((3, 4), np.nan)
for i, sc in enumerate(SCN):
    for j, n in enumerate(SCALES):
        H[i, j] = h5[(h5.scenario == sc) & (h5.num_devices == n)]["pct_change"].iloc[0]
im = axh.imshow(-H, cmap="Blues", vmin=0, vmax=75, aspect="auto")
for i in range(3):
    for j in range(4):
        val = H[i, j]; axh.text(j, i, f"{val:.0f}%" if abs(val) >= 0.5 else "0%", ha="center", va="center", fontsize=8, color=("white" if -val > 40 else INK))
axh.set_xticks(range(4)); axh.set_xticklabels(SCALES); axh.set_yticks(range(3)); axh.set_yticklabels([SCN_LAB[s] for s in SCN])
axh.set_xlabel("IoT devices"); axh.tick_params(length=0)
for sp in axh.spines.values(): sp.set_visible(False)
axh.set_title("energy per benign kpkt, S4 vs S1", loc="left"); panel_letter(axh, "d")
cb = fig.colorbar(im, ax=axh, fraction=0.05, pad=0.03); cb.set_label("saving (%)", fontsize=7); cb.ax.tick_params(labelsize=7)
hs = [plt.Line2D([0], [0], color=COL[s], marker=MK[s], ms=4, lw=1.2, ls=LS[s], label=NAME[s]) for s in ["S2", "S3", "S4", "S5", "S6"]]
fig.legend(handles=hs, loc="lower center", ncol=5, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0), handlelength=2.0, columnspacing=1.2)
save_check(fig, "fig04_energy", 7.2)

# ------------------------------------------------------------------------------------------------ Figure 5: EDP by scale
pw = cm.pivot_table(index=["scenario", "num_devices"], columns="S", values="edp_pw")
fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.9), sharey=True)
fig.subplots_adjust(left=0.075, right=0.995, top=0.88, bottom=0.30, wspace=0.07)
for ax, sc, let in zip(axes, SCN, "abc"):
    for s in ["S1", "S4", "S6", "S5", "S7"]:
        y = [pw.loc[(sc, n), s] for n in SCALES]
        ax.plot(range(4), y, color=COL[s], marker=MK[s], ms=4.5, lw=1.3, ls=LS[s], zorder=(4 if s in ("S5", "S1") else 3))
    ax.set_yscale("log"); ax.set_xticks(range(4)); ax.set_xticklabels(SCALES); ax.set_xlim(-0.2, 3.2)
    ax.set_xlabel("IoT devices"); ax.set_title(SCN_LAB[sc], loc="left"); panel_letter(ax, let, dx=-0.12 if let != "a" else -0.2)
axes[0].set_ylabel("packet-weighted EDP (J s)")
axes[0].annotate("S4 and S6 degrade\nat 100 devices", xy=(1, 11.0), xytext=(1.25, 90), fontsize=7, color=INK, arrowprops=dict(arrowstyle="-", color=GREY, lw=0.7), ha="left")
axes[2].annotate("S1 overloads\n(39,306)", xy=(3, 39306), xytext=(1.55, 2500), fontsize=7, color=INK, arrowprops=dict(arrowstyle="-", color=GREY, lw=0.7), ha="left")
hs = [plt.Line2D([0], [0], color=COL[s], marker=MK[s], ms=4.5, lw=1.3, ls=LS[s], label=NAME[s]) for s in ["S1", "S4", "S6", "S5", "S7"]]
fig.legend(handles=hs, loc="lower center", ncol=5, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0), handlelength=2.0, columnspacing=1.0)
save_check(fig, "fig05_edp", 7.2)

# ------------------------------------------------------------------------------------------------ Figure 6: detector
xg = pd.read_csv(DATA + "/standalone_xgboost.csv")
imp = pd.read_csv(SNAP + "/standalone_xgboost_importance_v9.csv"); imp.columns = ["feature", "imp"]
fig = plt.figure(figsize=(7.0, 2.9))
gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.55, left=0.07, right=0.985, top=0.88, bottom=0.34)
ax1 = fig.add_subplot(gs[0]); ax2 = fig.add_subplot(gs[1])
mets = ["accuracy", "precision", "recall", "f1", "auc"]; labs = ["accuracy", "precision", "recall", "F1", "AUC"]
w = 0.38
for k, (col, nm) in enumerate(zip([BLUE_DARK, ORANGE], ["A: random 80/20 split", "B: train Mon-Wed, test Thu-Fri"])):
    vals = [xg.iloc[k][m] for m in mets]
    b = ax1.bar(np.arange(5) + (k - 0.5) * w, vals, w, color=col, label=nm)
    for i, t in enumerate(vals):
        if k == 1 and mets[i] in ("recall", "accuracy", "auc", "f1"):
            ax1.text(i + (k - 0.5) * w, t + 0.015, f"{t:.2f}", ha="center", fontsize=7, color=INK)
ax1.set_xticks(range(5)); ax1.set_xticklabels(labs); ax1.set_ylim(0, 1.5); ax1.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax1.set_ylabel("score")
ax1.legend(loc="upper center", ncol=1, fontsize=7, bbox_to_anchor=(0.5, 1.0), handlelength=1.2)
ax1.set_title("79-feature XGBoost, CICIDS2017", loc="left"); panel_letter(ax1, "a")
top = imp.head(8).iloc[::-1]
ax2.barh(range(8), top.imp.values, color=BLUE_DARK, height=0.62)
ax2.set_yticks(range(8)); ax2.set_yticklabels(top.feature.values, fontsize=7)
for i, t in enumerate(top.imp.values): ax2.text(t + 0.005, i, f"{t:.2f}", va="center", fontsize=7)
ax2.set_xlim(0, 0.34); ax2.set_xlabel("feature importance (gain share)")
ax2.set_title("top 8 of 79 features, split A", loc="left"); panel_letter(ax2, "b", dx=-0.62)
save_check(fig, "fig06_detector", 7.2)
