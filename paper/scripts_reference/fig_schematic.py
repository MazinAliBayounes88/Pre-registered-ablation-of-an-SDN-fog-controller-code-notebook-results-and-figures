# Figures 1 and 2 (schematics). exec(open(figpre).read()) first.
import textwrap
# ------------------------------------------------------------------------------------------------ Figure 1: framework
fig = plt.figure(figsize=(7.2, 3.9))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
T7 = 7; T8 = 8

# devices
box(ax, 0.005, 0.40, 0.125, 0.46, fc="#F5F5F5")
ax.text(0.0675, 0.80, "IoT\ndevices", ha="center", va="center", fontsize=T8, weight="bold")
ax.text(0.0675, 0.70, "50 to 400", ha="center", va="center", fontsize=T7, color=GREY)
for i, (lab, c) in enumerate([("normal", GREEN), ("critical", BLUE_DARK), ("DDoS", ALARM)]):
    y = 0.60 - i * 0.075
    ax.add_patch(Circle((0.03, y), 0.010, fc=c, ec="none", zorder=3))
    ax.text(0.048, y, lab, ha="left", va="center", fontsize=T7)

# switches
box(ax, 0.165, 0.40, 0.14, 0.46, fc="#F5F5F5")
ax.text(0.235, 0.795, "OpenFlow\nswitches", ha="center", va="center", fontsize=T8, weight="bold")
ax.text(0.235, 0.62, "flow records\nto 15 features", ha="center", va="center", fontsize=T7, color=GREY)
ax.text(0.235, 0.485, "ACL: one drop\nrule per flag", ha="center", va="center", fontsize=T7, color=GREY)
arrow(ax, (0.13, 0.63), (0.165, 0.63))

# controller
box(ax, 0.43, 0.15, 0.37, 0.80, fc="#FBFBFB", ec=INK, lw=1.0, r=0.015)
ax.text(0.615, 0.915, "Fog SDN controller", ha="center", va="center", fontsize=T8, weight="bold")
box(ax, 0.445, 0.655, 0.275, 0.20, "XGBoost\nflow detector\nthreat flag per flow", fc="#E3F1FA", ec=SKY, fs=T7)
box(ax, 0.445, 0.405, 0.275, 0.18, "load forecaster\nLSTM (S5) or MA(10) (S7)", fc="#FCEFD0", ec=ORANGE, fs=T7)
box(ax, 0.445, 0.175, 0.275, 0.16, "node-activation policy\nPPO agent", fc="#DDF1EA", ec=GREEN, fs=T7)
arrow(ax, (0.5825, 0.405), (0.5825, 0.335))
ax.text(0.59, 0.37, "forecast", ha="left", va="center", fontsize=T7, color=GREY)
arrow(ax, (0.72, 0.755), (0.72, 0.255), ls="--", rad=-0.45, color=SKY)
ax.text(0.765, 0.50, "threat\ninput", ha="center", va="center", fontsize=T7, color=GREY)
arrow(ax, (0.305, 0.74), (0.445, 0.76))
ax.text(0.375, 0.805, "flow stats", ha="center", va="center", fontsize=T7, color=GREY)
arrow(ax, (0.445, 0.69), (0.305, 0.545), ls="--", color=ALARM)
ax.text(0.385, 0.585, "ACL rules", ha="center", va="center", fontsize=T7, color=ALARM)

# fog nodes
box(ax, 0.84, 0.40, 0.155, 0.46, fc="#F5F5F5")
ax.text(0.9175, 0.82, "Fog nodes", ha="center", va="center", fontsize=T8, weight="bold")
ax.text(0.9175, 0.75, "N = 5 nodes\n20k pps each", ha="center", va="center", fontsize=T7, color=GREY)
for i in range(5):
    ax.add_patch(Circle((0.86 + i * 0.027, 0.655), 0.0115, fc=(GREEN if i < 3 else "white"), ec=GREEN, lw=1.0, zorder=3))
ax.text(0.9175, 0.585, "n_t active,\nthe rest asleep", ha="center", va="center", fontsize=T7)
ax.text(0.9175, 0.465, "asleep 0.5 W\nidle 5 W, max 15 W", ha="center", va="center", fontsize=T7, color=GREY)
arrow(ax, (0.72, 0.255), (0.90, 0.40))
ax.text(0.79, 0.385, "n_t", ha="center", va="center", fontsize=T7, color=GREY)

# outputs
box(ax, 0.84, 0.155, 0.155, 0.17, "energy, delay, EDP\ngoodput, attack pass", fc="#FFFFFF", fs=T7)
arrow(ax, (0.9175, 0.40), (0.9175, 0.325))

# evaluation paths
box(ax, 0.005, 0.015, 0.40, 0.105, "Path A: trace-driven simulator\n900 s runs, 30 seeds, systems S1 to S7", fc="#EDEDED", ec="none", fs=T7)
box(ax, 0.425, 0.015, 0.57, 0.105, "Path B: ns-3.40 with OFSwitch13, real OpenFlow ACL\nswitch-count sweep, no energy or ML model", fc="#EDEDED", ec="none", fs=T7)
save_check(fig, "fig01_framework", 7.2)

# ------------------------------------------------------------------------------------------------ Figure 2: design
fig = plt.figure(figsize=(7.2, 3.3))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.05, left=0.01, right=0.995, top=0.97, bottom=0.03)
axm = fig.add_subplot(gs[0]); axm.set_xlim(0, 1); axm.set_ylim(0, 1); axm.axis("off")
axp = fig.add_subplot(gs[1]); axp.set_xlim(0, 1); axp.set_ylim(0, 1); axp.axis("off")

rows = [("S1", "Round-Robin", "none", "none", "all nodes on"),
        ("S2", "detector only", "XGBoost", "none", "all nodes on"),
        ("S3", "PPO only", "none", "none", "PPO"),
        ("S4", "detector + PPO", "XGBoost", "none", "PPO (aware)"),
        ("S4b", "threat-blind", "XGBoost", "none", "PPO (blind)"),
        ("S5", "LSTM variant", "XGBoost", "LSTM", "PPO"),
        ("S6", "closed form", "XGBoost", "none", "closed form"),
        ("S7", "MA(10) variant", "XGBoost", "MA(10)", "PPO")]
x0 = [0.0, 0.07, 0.40, 0.60, 0.785]
heads = ["", "system", "detector", "forecast", "node policy"]
ytop = 0.855; dy = 0.095
for j, h in enumerate(heads):
    if h:
        axm.text(x0[j] + 0.005, 0.965, h, ha="left", va="center", fontsize=8, weight="bold")
axm.plot([0, 1], [0.925, 0.925], color=INK, lw=0.8)
for i, (k, nm, det, fc_, pol) in enumerate(rows):
    y = ytop - i * dy
    if k in ("S4", "S4b", "S5"):
        axm.add_patch(Rectangle((0, y - dy / 2 + 0.004), 1.0, dy - 0.008, fc="#F2F2F2", ec="none", zorder=0))
    axm.add_patch(Circle((0.022, y), 0.017, fc=COL[k], ec="none", zorder=3))
    axm.text(x0[1] + 0.005, y, f"{k}  {nm}", ha="left", va="center", fontsize=7)
    for j, v in enumerate([det, fc_, pol], start=2):
        axm.text(x0[j] + 0.005, y, v, ha="left", va="center", fontsize=7, color=(GREY if v == "none" else INK))
note = "Isolating pairs: S4 vs S4b (threat input), S5 vs S7 (LSTM vs moving average), S4 vs S6 (PPO vs closed form), S2 vs S1 (filtering alone), S3 vs S4 (detector)."
axm.text(0.0, 0.07, "\n".join(textwrap.wrap(note, 62)), fontsize=7, color=GREY, va="center", ha="left", linespacing=1.2)

steps = [("Pre-registration", "V9_PREREG.md, SHA-256 a7bd4d3e...; hypotheses, tests and the title rule fixed before any v9 run", "#F5F5F5"),
         ("Data", "CICIDS2017: flow pool (Mon benign, Fri-PM DDoS) trains the detector; 60 s real series, train Mon-Wed, test Thu-Fri (16 windows)", "#E3F1FA"),
         ("Sweeps", "main 2,880; real 2,520; temporal 3,960; comparator 360; tau x rho 1,800; wake 960; agent variance 600 runs", "#FCEFD0"),
         ("Tests", "paired differences with 95% CI, paired t and Wilcoxon, Holm correction; 30 seeds (windows in the real arm)", "#DDF1EA")]
yy = 0.97; hh = 0.20; gap = 0.045
for i, (t, d, c) in enumerate(steps):
    y = yy - hh - i * (hh + gap)
    box(axp, 0.02, y, 0.96, hh, fc=c, ec=GREY, r=0.02)
    axp.text(0.05, y + hh - 0.045, t, ha="left", va="center", fontsize=8, weight="bold")
    axp.text(0.05, y + 0.075, "\n".join(textwrap.wrap(d, 56, break_on_hyphens=False)), ha="left", va="center", fontsize=7, linespacing=1.15)
    if i < 3:
        arrow(axp, (0.5, y), (0.5, y - gap), lw=0.9)
save_check(fig, "fig02_design", 7.2)
