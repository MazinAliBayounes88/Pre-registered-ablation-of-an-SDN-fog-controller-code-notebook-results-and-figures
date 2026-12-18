# Figures 12-13 (Path B). exec(figpre) first.
from matplotlib.ticker import ScalarFormatter, NullFormatter
SCOL = {"normal": GREEN, "critical_health": BLUE_DARK, "ddos": ALARM}
sw = pd.read_csv(DATA + "/pathb_count_sweep.csv"); pr = pd.read_csv(DATA + "/pathb_paired.csv")

# ------------------------------------------------------------------------------------------------ Figure 12: Path B set-up
fig = plt.figure(figsize=(7.1, 3.5))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
# controller
box(ax, 0.12, 0.80, 0.34, 0.12, "internal OpenFlow 1.3 controller\n(OFSwitch13 5.2.3)", fc="#F5F5F5", fs=7)
ax.text(0.035, 0.975, "example: n = 3 active switches, 16 devices", fontsize=8, weight="bold", va="center")
groups = [("switch 1", 0.01, 5, "server\n+ 4 benign clients"), ("switch 2", 0.21, 5, "server + 2 benign\n+ 2 idle devices"), ("switch 3", 0.41, 6, "server\n+ 5 attackers")]
gx = [0.075, 0.325, 0.575]
for (nm, x0, nd, lab), cx in zip(groups, gx):
    box(ax, x0, 0.56, 0.17, 0.12, nm, fc="#E3F1FA", ec=SKY, fs=7.5, weight="bold")
    arrow(ax, (x0 + 0.085, 0.80), (x0 + 0.085, 0.68), ls="--", lw=0.8, style="-")
    ax.text(x0 + 0.085, 0.37, lab, ha="center", va="center", fontsize=7, color=GREY)
# devices
def dev(x, y, kind):
    if kind == "srv": ax.add_patch(Rectangle((x - 0.012, y - 0.02), 0.024, 0.04, fc=INK, ec="none", zorder=3))
    elif kind == "ben": ax.add_patch(Circle((x, y), 0.0125, fc=GREEN, ec="none", zorder=3))
    elif kind == "atk": ax.add_patch(Circle((x, y), 0.0125, fc=ALARM, ec="none", zorder=3))
    else: ax.add_patch(Circle((x, y), 0.0125, fc="white", ec=GREY, lw=0.8, zorder=3))
    ax.plot([x, x], [y + 0.02, 0.56], color=GREY, lw=0.5, zorder=1)
layout = {0: ["srv", "ben", "ben", "ben", "ben"], 1: ["srv", "ben", "ben", "idle", "idle"], 2: ["srv", "atk", "atk", "atk", "atk", "atk"]}
for k, (nm, x0, nd, lab) in enumerate(groups):
    kinds = layout[k]
    for i, kd in enumerate(kinds):
        dev(x0 + 0.012 + i * (0.146 / max(1, len(kinds) - 1)), 0.47, kd)
# legend
lx = 0.01
for kd, lab in [("srv", "echo server"), ("ben", "benign client (20 pps)"), ("atk", "attacker (200 pps)"), ("idle", "idle")]:
    dev(lx + 0.012, 0.17, kd); ax.lines[-1].set_visible(False)
    ax.text(lx + 0.03, 0.17, lab, fontsize=7, va="center"); lx += 0.045 + 0.0078 * len(lab)
ax.text(0.01, 0.07, "links 100 Mbps (nominal) or 10 Mbps (stress); one subnet per switch, no inter-switch link; 10 s runs", fontsize=7, color=GREY, va="center")
# timeline panel
tl = fig.add_axes([0.66, 0.26, 0.33, 0.52]); tl.set_xlim(0, 10); tl.set_ylim(0, 3)
tl.set_yticks([]); tl.spines[["left", "right", "top"]].set_visible(False); tl.set_xlabel("time in the DDoS scenario (s)")
tl.add_patch(Rectangle((1.25, 1.9), 7.75, 0.5, fc="#E3F1FA", ec="none")); tl.text(5.1, 2.15, "benign traffic", fontsize=7, va="center", ha="center")
tl.add_patch(Rectangle((1.25, 1.0), 2.25, 0.5, fc="#F7DCCB", ec="none")); tl.add_patch(Rectangle((3.5, 1.0), 5.5, 0.5, fc="#F7DCCB", ec="none", hatch="////", lw=0))
tl.text(2.4, 1.25, "attack", fontsize=7, va="center", ha="center"); tl.text(6.25, 1.25, "dropped by ACL", fontsize=7, va="center", ha="center", color=INK, bbox=dict(fc="white", ec="none", pad=1.0, alpha=0.85))
tl.axvline(1.5, color=INK, lw=0.8, ls=":"); tl.axvline(3.5, color=INK, lw=0.8)
tl.text(1.45, 0.45, "flows\nflagged", fontsize=7, ha="right", va="center"); tl.text(3.55, 0.45, "ACL installed\n(+2.0 s, assumed)", fontsize=7, ha="left", va="center")
tl.set_xticks([0, 1.5, 3.5, 10])
tl.set_title("when the ACL acts (flows run 1.0-1.5 s to 9 s)", loc="left", fontsize=8)
panel_letter(tl, "b", dx=-0.12)
ax.text(0.0, 1.0, "", fontsize=1)
fig.text(0.002, 0.985, "a", fontsize=10, weight="bold", va="top")
save_check(fig, "fig12_pathb_setup", 7.2)

# ------------------------------------------------------------------------------------------------ Figure 13: Path B results
fig = plt.figure(figsize=(7.0, 4.9))
gs = fig.add_gridspec(2, 2, hspace=0.62, wspace=0.38, left=0.1, right=0.99, top=0.93, bottom=0.15)
a1, a2, a3, a4 = [fig.add_subplot(gs[i // 2, i % 2]) for i in range(4)]
for ax, link, ttl, let in [(a1, "nominal", "100 Mbps links", "a"), (a2, "stress", "10 Mbps links", "b")]:
    for sc in SCN:
        g = sw[(sw.link == link) & (sw.scenario == sc)].sort_values("n_switches")
        ax.plot(g.n_switches, g.benign_delay_ms, marker="o", color=SCOL[sc], ms=4, lw=1.3, ls=("--" if sc == "critical_health" else "-"))
    ax.set_xticks(range(1, 6)); ax.set_xlabel("active switches n"); ax.set_ylabel("mean benign delay (ms)")
    ax.set_title(ttl, loc="left"); panel_letter(ax, let, dx=-0.24)
a2.set_yscale("log"); a2.set_yticks([1, 2, 5, 10, 20, 50, 100, 200]); a2.yaxis.set_major_formatter(ScalarFormatter()); a2.yaxis.set_minor_formatter(NullFormatter())
a2.annotate("DDoS, n = 1:\n161 ms, 58% of benign\npackets lost", xy=(1, 161), xytext=(1.55, 40), fontsize=7, arrowprops=dict(arrowstyle="-", color=GREY, lw=0.7))
a1.set_ylim(0.1, 0.32)
hl = [plt.Line2D([0], [0], color=SCOL[sc], marker="o", ms=4, lw=1.3, ls=("--" if sc == "critical_health" else "-"), label=lab) for sc, lab in [("normal", "normal"), ("critical_health", "critical health"), ("ddos", "DDoS")]]
a1.legend(handles=hl, loc="upper right", fontsize=7, handlelength=1.8, bbox_to_anchor=(1.0, 1.0))
a1.set_xlim(0.7, 5.3); a2.set_xlim(0.7, 5.3)

# attack loss bars
bars = [("100 Mbps", 0.0, 70.84), ("10 Mbps", 10.69, 72.89)]
for i, (lab, no, yes) in enumerate(bars):
    a3.bar(i - 0.19, no, 0.36, color=GREY); a3.bar(i + 0.19, yes, 0.36, color=ALARM)
    a3.text(i - 0.19, no + 2, f"{no:.0f}%" if no == 0 else f"{no:.1f}%", ha="center", fontsize=7); a3.text(i + 0.19, yes + 2, f"{yes:.0f}%", ha="center", fontsize=7)
a3.set_xticks([0, 1]); a3.set_xticklabels(["100 Mbps", "10 Mbps"]); a3.set_ylim(0, 110); a3.set_ylabel("attack packets lost (%)")
from matplotlib.patches import Patch
a3.legend(handles=[Patch(fc=GREY, label="no ACL"), Patch(fc=ALARM, label="with ACL")], loc="upper left", fontsize=7, handlelength=1.0, bbox_to_anchor=(0.0, 1.0))
a3.set_title("DDoS: effect of the ACL", loc="left"); panel_letter(a3, "c", dx=-0.24)

ps = pr[pr.unit == "us"].reset_index(drop=True)
labs = ["normal, 100 Mbps", "DDoS, 100 Mbps", "normal, 10 Mbps", "DDoS, 10 Mbps"]
order = ["normal nominal", "ddos nominal", "normal stress", "ddos stress"]
for i, key in enumerate(order):
    r = ps[ps.metric.str.startswith(key)].iloc[0]
    y = 3 - i
    a4.plot([r.lo, r.hi], [y, y], color=COL["S5"], lw=1.4); a4.plot(r["diff"], y, "o", color=COL["S5"], ms=5)
    a4.text(112, y, f"{r['diff']:+.0f} [{r.lo:.0f}, {r.hi:.0f}]", fontsize=7, va="center", ha="left")
a4.axvline(0, color=INK, lw=0.7); a4.set_yticks([3, 2, 1, 0]); a4.set_yticklabels(labs, fontsize=7); a4.set_xlim(-20, 200); a4.set_xticks([0, 50, 100])
a4.set_xlabel("benign delay, S5 counts minus S1 (us)"); a4.set_ylim(-0.6, 3.6)
a4.set_title("delay cost of consolidation", loc="left"); panel_letter(a4, "d", dx=-0.62)
save_check(fig, "fig13_pathb_results", 7.2)
