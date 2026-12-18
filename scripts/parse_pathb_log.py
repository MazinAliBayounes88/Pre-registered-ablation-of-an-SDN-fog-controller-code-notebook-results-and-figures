"""Parse the Path B (ns-3 / OFSwitch13) printout saved in results/pathb/pathb_cell139_stdout.txt into CSV files.

Why this exists: the per-run ns-3 result files were written to Google Drive by the notebook and were not part of the
frozen snapshot (SNAPSHOT_MANIFEST.json lists 0 Path B files). What survives is the text the notebook printed
(cell 139 of notebooks/SDN_Fog_Framework_v9.ipynb). This script turns that text into tables. It does not run ns-3.

Precision note: the 240 per-run lines print delay with 3 decimals in ms and loss with 3 decimals in percent, so
anything recomputed from them is rounded. The three summary tables in the printout carry full precision (6 decimals
in seconds, ratios) and are the source for the numbers quoted in the paper.

Usage: python scripts/parse_pathb_log.py [--log FILE] [--out DIR]
"""
import argparse, pathlib, re
import pandas as pd

root = pathlib.Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--log", default=str(root / "results" / "pathb" / "pathb_cell139_stdout.txt"))
ap.add_argument("--out", default=str(root / "results" / "pathb"))
a = ap.parse_args()
lines = pathlib.Path(a.log).read_text(encoding="utf8").splitlines()
out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
NUM = r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"

# 1) one line per ns-3 run --------------------------------------------------------------------------------------
run_re = re.compile(rf"^\s+(main_(\w+?)_system(\d)_acl(\d)_(normal|critical_health|ddos)_n(\d)_rep(\d+))\s+(\w+)\s+"
                    rf"benign delay=\s*({NUM}) ms\s+benign loss=({NUM})%\s+attack loss=({NUM})%")
rows = []
for l in lines:
    m = run_re.match(l)
    if m:
        rid, link, system, acl, scen, n, rep, status, d, bl, al = m.groups()
        rows.append(dict(run_id=rid, link=link, system=f"S{system}", acl=int(acl), scenario=scen, n_switches=int(n),
                         rep=int(rep), status=status, benign_delay_ms=float(d), benign_loss_pct=float(bl), attack_loss_pct=float(al)))
runs = pd.DataFrame(rows)
runs.to_csv(out / "pathb_runs_main.csv", index=False)

# 2) per-configuration table (mean / std over replications) --------------------------------------------------------
metrics = ["benign_mean_delay_sec", "benign_loss_ratio", "benign_unflagged_loss_ratio", "benign_flagged_loss_ratio",
           "attack_loss_ratio", "benign_throughput_kbps", "benign_tx", "attack_tx", "n_flagged_benign", "n_flagged_attack"]
i0 = next(i for i, l in enumerate(lines) if "per configuration (mean / std over replications)" in l)
cfg_rows, link, scen = [], None, None
for l in lines[i0 + 3:]:
    if not l.strip() or l.startswith("Offered-load"):
        break
    if l.lstrip().startswith(("link", "scenario", "config")):
        continue
    nums = re.findall(NUM, l)
    if len(nums) < 21:
        continue
    tail = re.search(rf"((?:\s+{NUM}){{21}})\s*$", l)
    values = re.findall(NUM, tail.group(1))
    label = l[: tail.start()].strip()
    # the printed row is: [link] [scenario] config n_active then 20 numbers; link / scenario are blank on continued rows
    mm = re.match(r"^(?:(nominal|stress)\s+)?(?:(normal|critical_health|ddos)\s+)?(.+)$", label)
    link = mm.group(1) or link
    scen = mm.group(2) or scen
    config = mm.group(3).strip()
    rec = dict(link=link, scenario=scen, config=config, n_active=int(float(values[0])))
    for k, name in enumerate(metrics):
        rec[name + "_mean"] = float(values[1 + 2 * k]); rec[name + "_std"] = float(values[2 + 2 * k])
    cfg_rows.append(rec)
pd.DataFrame(cfg_rows).to_csv(out / "pathb_per_config.csv", index=False)

# 3) headline paired difference S5(+ACL) minus S1 ------------------------------------------------------------------
i1 = next(i for i, l in enumerate(lines) if "headline paired difference" in l)
pair_re = re.compile(rf"^\s*(nominal|stress)\s+(normal|critical_health|ddos)\s+(S5: PPO n sw \+ ACL)\s+(S1: 5 sw, no ACL)\s+(\w+)\s+(\d+)\s+({NUM})\s+({NUM})\s+({NUM})\s+({NUM})\s*$")
pr = []
for l in lines[i1 + 2: i1 + 30]:
    m = pair_re.match(l)
    if m:
        lk, sc, A, B, met, n, d, lo, hi, mb = m.groups()
        pr.append(dict(link=lk, scenario=sc, A=A, B=B, metric=met, n_reps=int(n), mean_diff_A_minus_B=float(d), ci95_lo=float(lo), ci95_hi=float(hi), mean_B=float(mb)))
pd.DataFrame(pr).to_csv(out / "pathb_headline_paired.csv", index=False)

# 4) delay / loss against the number of active switches (no ACL) ----------------------------------------------------
i2 = next(i for i, l in enumerate(lines) if "delay / loss vs number of active switches" in l)
sw_re = re.compile(rf"^\s*(?:(nominal|stress)\s+)?(?:(normal|critical_health|ddos)\s+)?(\d)\s+((?:{NUM}\s*){{6}})$")
sw, link, scen = [], None, None
for l in lines[i2 + 1:]:
    m = sw_re.match(l)
    if not m:
        continue
    lk, sc, n, vals = m.groups()
    link = lk or link; scen = sc or scen
    v = [float(x) for x in re.findall(NUM, vals)]
    sw.append(dict(link=link, scenario=scen, n_active=int(n), benign_delay_sec_mean=v[0], benign_delay_sec_std=v[1],
                   benign_loss_ratio_mean=v[2], benign_loss_ratio_std=v[3], attack_loss_ratio_mean=v[4], attack_loss_ratio_std=v[5]))
pd.DataFrame(sw).to_csv(out / "pathb_delay_loss_vs_switches.csv", index=False)
print(f"runs {len(runs)} | per-config rows {len(cfg_rows)} | paired rows {len(pr)} | switch-sweep rows {len(sw)} -> {out}")
