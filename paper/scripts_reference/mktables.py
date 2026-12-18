"""Generate LaTeX tables from the frozen-number files so that no number is typed by hand."""
import json, pandas as pd, numpy as np

ROOT = "<WORKING_FOLDER>"
d = json.load(open(ROOT + "/data/nums.json"))
out = []


def f(x, k=2):
    return f"{x:.{k}f}"


def sci(x):
    return f"{x:,.0f}" if x >= 1000 else (f"{x:.2f}" if x < 100 else f"{x:.1f}")


# ---------------------------------------------------------------- Table: energy / overload / security / goodput (pooled)
sysn = ["S1", "S2", "S3", "S4", "S4b", "S5", "S6", "S7"]
lab = {"S1": "S1 Round-robin", "S2": "S2 Detector only", "S3": "S3 PPO only", "S4": "S4 Detector + PPO", "S4b": "S4b Threat-blind PPO",
       "S5": "S5 LSTM + detector + PPO", "S6": "S6 Closed form", "S7": "S7 MA(10) + detector + PPO"}
rows = []
for s in sysn:
    e = d["energy_mean_J"][s] / 1000
    ov = d["energy_saving_pooled_overall"][s]
    sc = d["energy_saving_pooled_by_scenario"][s]
    fm = lambda v: "0" if abs(v) < 0.05 else f"{v:.1f}"
    rows.append(f"{lab[s]} & {e:.1f} & {fm(ov)} & {fm(sc['normal'])} & {fm(sc['critical_health'])} & {fm(sc['ddos'])} & "
                f"{d['overloaded_fraction_pct'][s]:.3f} & {d['attack_pass_ddos_pct'][s]:.2f} & {d['goodput_pct'][s]:.3f} \\\\")
t = r"""\begin{table*}[t]
\centering
\caption{Energy, overload, mitigation and goodput of the eight variants in the main sweep (2,880 runs). Energy change is the ratio of mean energies against \sys{S1}, pooled over fleet sizes and seeds (negative means savings). Overloaded is the share of intervals in which at least one active node is at or above capacity. Attack pass is the admitted share of attack traffic in the DDoS scenario. Goodput is the delivered share of benign traffic, over all scenarios.}
\label{tab:energy}
\footnotesize
\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
 & \multicolumn{1}{c}{Energy} & \multicolumn{4}{c}{Energy change vs \sys{S1} (\%)} & \multicolumn{1}{c}{Overloaded} & \multicolumn{1}{c}{Attack pass} & \multicolumn{1}{c}{Goodput} \\
\cmidrule(lr){3-6}
System & per run (kJ) & overall & normal & crit. health & DDoS & intervals (\%) & DDoS (\%) & (\%) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
out.append(t)

# ---------------------------------------------------------------- Table: EDP_pw by scenario and scale
sc_lab = {"normal": "Normal", "critical_health": "Critical health", "ddos": "DDoS"}
cols = ["S1", "S4", "S5", "S6", "S7"]
rows = []
for sc in ["normal", "critical_health", "ddos"]:
    for i, n in enumerate(["50", "100", "200", "400"]):
        vals = {s: d["edp_pw_by_scale"][s][sc][n] for s in cols}
        rnd = {s: float(f"{v:.3g}") if v < 1000 else round(v) for s, v in vals.items()}
        best = min(rnd.values())
        cells = []
        for s in cols:
            v = vals[s]
            txt = f"{v:,.0f}" if v >= 1000 else (f"{v:.2f}" if v < 100 else f"{v:.1f}")
            cells.append(r"\textbf{" + txt + "}" if rnd[s] == best else txt)
        first = (r"\multirow{4}{*}{" + sc_lab[sc] + "}") if i == 0 else ""
        rows.append(f"{first} & {n} & " + " & ".join(cells) + r" \\")
    if sc != "ddos":
        rows.append(r"\midrule")
t = r"""\begin{table}[t]
\centering
\caption{Packet-weighted energy-delay product $\EDPpw$ (J$\cdot$s; lower is better) by scenario and fleet size, main sweep, mean over 30 seeds. Bold marks the lowest value in a row after rounding to three significant digits. \sys{S2} equals \sys{S1} outside DDoS and \sys{S3} equals \sys{S4} outside DDoS, so both are omitted.}
\label{tab:edp}
\footnotesize
\begin{tabular}{@{}llrrrrr@{}}
\toprule
Scenario & Devices & \sys{S1} & \sys{S4} & \sys{S5} & \sys{S6} & \sys{S7} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
out.append(t)

# ---------------------------------------------------------------- Table: real arm
rows = []
short = {"S1": "S1 Round-robin", "S3": "S3 PPO only", "S4": "S4 Detector+PPO", "S4b": "S4b Blind PPO", "S5": "S5 LSTM", "S6": "S6 Closed form", "S7": "S7 MA(10)"}
for s in ["S1", "S3", "S4", "S4b", "S5", "S6", "S7"]:
    rows.append(f"{short[s]} & {d['real_edp_pw_mean'][s]:,.1f} & {d['real_edp_pw_median'][s]:,.1f} & {d['real_energy_J_mean'][s]:,.0f} \\\\")
t = r"""\begin{table}[t]
\centering
\caption{Real-timestamp arm (2,520 runs; 16 held-out windows as the unit of analysis). $\EDPpw$ is heavy-tailed, so mean and median are both given. Energy is the mean per 60-interval run.}
\label{tab:real}
\footnotesize
\begin{tabular}{@{}lrrr@{}}
\toprule
System & Mean $\EDPpw$ & Median $\EDPpw$ & Energy (J) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
out.append(t)

# ---------------------------------------------------------------- Table: Path B count sweep
cs = pd.read_csv(ROOT + "/data/pathb_count_sweep.csv")
rows = []
for n in range(1, 6):
    g = lambda link, sc, col: cs[(cs.link == link) & (cs.scenario == sc) & (cs.n_switches == n)][col].iloc[0]
    bl = g("stress", "ddos", "benign_loss_pct"); al = g("stress", "ddos", "attack_loss_pct")
    rows.append(f"{n} & {g('nominal','normal','benign_delay_ms'):.3f} & {g('nominal','ddos','benign_delay_ms'):.3f} & "
                f"{g('stress','normal','benign_delay_ms'):.3f} & {g('stress','ddos','benign_delay_ms'):.3f} & {bl:.2f} & {al:.1f} \\\\")
t = r"""\begin{table}[t]
\centering
\caption{Path B, effect of the number of active switches (no ACL; 16 devices, 10-s runs). Delay is the mean benign one-way delay in ms. The last two columns are the loss in the DDoS scenario on the 10~Mbit/s links.}
\label{tab:pbcount}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}rrrrrrr@{}}
\toprule
 & \multicolumn{2}{c}{Delay, 100M} & \multicolumn{2}{c}{Delay, 10M} & \multicolumn{2}{c}{Loss (\%), 10M} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
$n$ & normal & DDoS & normal & DDoS & benign & attack \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
out.append(t)

for nm, tx in zip(["tab_energy","tab_edp","tab_real","tab_pbcount"], out):
    open(ROOT + f"/tex/{nm}.tex", "w").write(tx)
print("wrote", len(out), "tables")
