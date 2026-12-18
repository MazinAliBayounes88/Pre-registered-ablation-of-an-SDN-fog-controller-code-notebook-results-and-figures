"""Checks that the numbers the README and the paper quote are in the shipped result files, and that shipped files are intact.

Run:  python tests/test_repo.py            (about 10 s)
      RUN_SLOW=1 python tests/test_repo.py (also re-runs scripts/calc.py and compares every table byte for byte, about 1-2 min)

What this does NOT do: it does not re-run the notebook, retrain any model or build ns-3. It checks arithmetic on shipped results.
"""
import hashlib, json, os, pathlib, subprocess, sys, tempfile, unittest
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
FROZEN = ROOT / "results" / "frozen_v9"
RES = FROZEN / "results"
TAB = ROOT / "results" / "tables"
PB = ROOT / "results" / "pathb"
PREREG_SHA = "a7bd4d3ebf4521552fa2d398246cde96a5449c3fa0b64ce6ee52b2a532b020b7"


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


class Integrity(unittest.TestCase):
    def test_prereg_hash(self):
        self.assertEqual(sha(ROOT / "docs" / "V9_PREREG.md"), PREREG_SHA)

    def test_frozen_snapshot_matches_its_manifest(self):
        man = json.loads((FROZEN / "SNAPSHOT_MANIFEST.json").read_text())
        self.assertEqual(man["n_files"], len(man["files"]))
        for f in man["files"]:
            p = FROZEN / f["file"]
            self.assertTrue(p.exists(), f["file"])
            self.assertEqual(sha(p), f["sha256"], f["file"])
            self.assertEqual(p.stat().st_size, f["bytes"], f["file"])

    def test_no_email_addresses_or_tokens_in_text_files(self):
        import re
        bad = []
        for p in ROOT.rglob("*"):
            if not p.is_file() or p.suffix.lower() in {".png", ".npz", ".zip", ".gz", ".pkl"}:
                continue
            if p.name == "test_repo.py":
                continue
            txt = p.read_text(encoding="utf8", errors="ignore")
            if re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z]{2,}", txt):
                bad.append(str(p.relative_to(ROOT)))
            if re.search(r"(?i)(api[_-]?key|secret|token)\s*[:=]\s*['\"][A-Za-z0-9_\-]{16,}", txt):
                bad.append("TOKEN? " + str(p.relative_to(ROOT)))
        # the notebook has email-like strings only inside library output if any; report them rather than ignore
        self.assertEqual(bad, [])


class MainSweep(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = pd.read_csv(RES / "all_results_v9.csv")
        cls.n = json.loads((TAB / "nums.json").read_text())

    def test_design(self):
        a = self.a
        self.assertEqual(len(a), 2880)
        self.assertEqual(a.system.nunique(), 8)
        self.assertEqual(sorted(a.num_devices.unique()), [50, 100, 200, 400])
        self.assertEqual(sorted(a.scenario.unique()), ["critical_health", "ddos", "normal"])
        self.assertEqual(sorted(a.seed.unique()), list(range(1001, 1031)))
        self.assertTrue((a.groupby(["system", "num_devices", "scenario"]).size() == 30).all())

    def test_energy_saving_s4_vs_s1(self):
        # pooled ratio of mean energies, as in the paper's Table 4 / Fig. 5
        m = self.a.groupby("system").energy_joules.mean()
        s = 100 * (m["system4_xgboost_ppo"] / m["system1_round_robin"] - 1)
        self.assertAlmostEqual(s, -30.5, delta=0.05)
        by = self.a.groupby(["system", "num_devices"]).energy_joules.mean().unstack()
        r = 100 * (by.loc["system4_xgboost_ppo"] / by.loc["system1_round_robin"] - 1)
        for k, v in {50: -62.2, 100: -43.2, 200: -21.0, 400: -14.1}.items():
            self.assertAlmostEqual(r[k], v, delta=0.05)
        for name, v in {"system5_lstm_xgboost_ppo": -31.0, "system7_ma_forecast_ppo": -30.9, "system6_analytic_reactive": -32.0}.items():
            self.assertAlmostEqual(100 * (m[name] / m["system1_round_robin"] - 1), v, delta=0.05)

    def test_attack_pass_rate_in_ddos(self):
        d = self.a[self.a.scenario == "ddos"]
        self.assertAlmostEqual(100 * d[d.system == "system4_xgboost_ppo"].attack_pass_rate.mean(), 1.31, delta=0.005)
        self.assertAlmostEqual(100 * d[d.system == "system1_round_robin"].attack_pass_rate.mean(), 100.0, delta=1e-9)

    def test_flow_level_blocking_vs_uniform(self):
        h1 = pd.read_csv(TAB / "H1_table.csv")
        b = h1[(h1.metric == "benign_block_rate") & (h1.scenario == "ddos")]
        self.assertEqual(len(b), 4)
        self.assertLess(b.mean_b.max(), 2.5e-7)          # flow-level
        self.assertAlmostEqual(b.mean_a.min(), 0.617, delta=0.0006)   # uniform-70
        self.assertAlmostEqual(b.mean_a.max(), 0.675, delta=0.0006)
        self.assertAlmostEqual(self.n["H1_benign_block_by_scenario"]["ddos"]["flow"] * 1e7, 2.4, delta=0.05)   # the paper's 2.4e-7
        self.assertTrue((b.mean_b <= 0.5 * b.mean_a).all())
        self.assertTrue((b.p_t_holm < 0.05).all())

    def test_h4_ppo_equals_closed_form(self):
        h4 = pd.read_csv(TAB / "H4_table.csv").set_index("scenario")
        allr = h4.loc["ALL"]
        self.assertAlmostEqual(allr.median_ratio_S4_over_S6, 1.0, delta=5e-4)
        self.assertGreaterEqual(allr.ci95_low, 0.98)
        self.assertLessEqual(allr.ci95_high, 1.02)
        self.assertTrue(h4.within_2pct.all())

    def test_h5_energy_per_benign_packet(self):
        h5 = pd.read_csv(TAB / "H5_table.csv")
        self.assertAlmostEqual(h5["pct_change"].mean(), -34.1, delta=0.05)
        self.assertAlmostEqual(h5["pct_change"].min(), -68.6, delta=0.05)
        self.assertAlmostEqual(h5["pct_change"].max(), 0.0, delta=0.05)

    def test_h2_threat_input_does_not_help(self):
        self.assertEqual(self.n["H2_aware_sig_better"], 3)
        self.assertEqual(self.n["H2_ddos_cells_aware_sig_better"], 1)       # needs >= 3 of 4 DDoS cells
        h2 = pd.read_csv(TAB / "H2_table.csv")
        other = h2[h2.scenario != "ddos"]
        worse = ((other.p_t_holm < 0.05) & (other.mean_diff_b_minus_a < 0)).sum()
        self.assertEqual(int(worse), 2)                                      # "significantly worse in 2/8 other cells"

    def test_h3_h3b_counts(self):
        self.assertEqual(self.n["H3_S5_better_sig_holm"], {"S5 vs S4": 4, "S5 vs S7": 2})
        self.assertEqual(self.n["H3b_S5_better_sig_holm"], {"S5 vs S4": 3, "S5 vs S7": 0})

    def test_closed_form_bound(self):
        b = self.n["bound"]
        self.assertEqual(b["refined closed form"]["n"], 2000)
        self.assertAlmostEqual(b["refined closed form"]["match"], 0.9995, places=4)
        self.assertAlmostEqual(b["naive closed form"]["match"], 0.203, places=3)


class Standalone(unittest.TestCase):
    def test_h6_forecast_on_held_out_days(self):
        j = json.loads((RES / "standalone_h6_v9.json").read_text())
        self.assertEqual(j["n_windows"], 16)
        self.assertAlmostEqual(j["median_mape_lstm"], 165.7, delta=0.05)
        self.assertAlmostEqual(j["median_mape_ma10"], 133.0, delta=0.05)
        self.assertAlmostEqual(j["median_paired_diff_lstm_minus_ma"], 29.1, delta=0.05)
        self.assertAlmostEqual(j["p_wilcoxon"] * 1e5, 3.05, delta=0.01)
        self.assertEqual(j["verdict"], "NOT SUPPORTED")
        w = pd.read_csv(TAB / "h6_windows.csv").pivot(index="window_id", columns="forecaster", values="mape")
        self.assertEqual(int((w["LSTM"] > w["moving average (10)"]).sum()), 16)   # LSTM worse in all 16 windows

    def test_standalone_xgboost_two_splits(self):
        x = pd.read_csv(TAB / "standalone_xgboost.csv")
        a, b = x.iloc[0], x.iloc[1]
        self.assertAlmostEqual(a.f1, 0.9978, places=4)
        self.assertAlmostEqual(b.recall, 0.282, places=3)
        self.assertAlmostEqual(b.f1, 0.439, places=3)
        self.assertEqual(int(b.n_test), 1162213)
        self.assertEqual(int(b.n_test_attack), 291139)
        self.assertEqual(int(a.n_features), 79)

    def test_in_loop_detector(self):
        m = json.loads((FROZEN / "models" / "v9" / "flow_pool" / "flow_pool_meta.json").read_text())
        self.assertEqual(m["n_test"], 104500)
        self.assertEqual((m["n_test_benign"], m["n_test_attack"]), (59000, 45500))
        self.assertAlmostEqual(m["offline_flow_accuracy"], 0.9995, places=4)
        self.assertAlmostEqual(m["offline_fpr"] * 1e5, 1.7, delta=0.05)
        self.assertEqual(len(m["features"]), 15)

    def test_ppo_decision_quality(self):
        q = pd.read_csv(TAB / "ppo_decision_quality.csv")
        held = q[q.loads.str.startswith("held-out")].set_index("agent")
        self.assertAlmostEqual(held.loc["PPO aware (S4)", "exact_match"], 0.979, places=3)
        self.assertAlmostEqual(held.loc["PPO blind (S4b)", "exact_match"], 0.982, places=3)
        self.assertTrue((held.within_one_node == 1.0).all())


class RealArm(unittest.TestCase):
    def test_sizes(self):
        self.assertEqual(len(pd.read_csv(RES / "real_results_v9.csv")), 2520)
        self.assertEqual(len(pd.read_csv(RES / "temporal_results_v9.csv")), 3960)
        self.assertEqual(len(pd.read_csv(RES / "comparator_results_v9.csv")), 360)


class PathB(unittest.TestCase):
    """Numbers parsed from the notebook's printed output (see results/pathb/README.md)."""

    @classmethod
    def setUpClass(cls):
        cls.runs = pd.read_csv(PB / "pathb_runs_main.csv")
        cls.pair = pd.read_csv(PB / "pathb_headline_paired.csv")
        cls.sw = pd.read_csv(PB / "pathb_delay_loss_vs_switches.csv")
        cls.cfg = pd.read_csv(PB / "pathb_per_config.csv")

    def P(self, link, scen, metric):
        r = self.pair[(self.pair.link == link) & (self.pair.scenario == scen) & (self.pair.metric == metric)]
        self.assertEqual(len(r), 1)
        return r.iloc[0]

    def test_runs(self):
        self.assertEqual(len(self.runs), 240)
        self.assertTrue((self.runs.status == "success").all())
        acl = self.runs[self.runs.acl == 1]
        self.assertEqual(acl.benign_loss_pct.max(), 0.0)           # no benign loss with the ACL in any run

    def test_offered_load_identity_in_log(self):
        log = (PB / "pathb_cell139_stdout.txt").read_text(encoding="utf8")
        self.assertIn("'max_benign_tx_spread': 0.0", log)
        self.assertIn("'max_attack_tx_spread': 0.0", log)
        self.assertIn("'identical': True", log)

    def test_counts_used(self):
        s5 = self.runs[self.runs.system == "S5"].groupby("scenario").n_switches.unique()
        self.assertEqual({k: list(v) for k, v in s5.items()}, {"critical_health": [5], "ddos": [4], "normal": [3]})

    def test_acl_attack_loss(self):
        a = self.P("nominal", "ddos", "attack_loss_ratio")
        self.assertAlmostEqual(a.mean_diff_A_minus_B, 0.7084, places=4)
        self.assertAlmostEqual(a.ci95_lo, 0.7052, places=4); self.assertAlmostEqual(a.ci95_hi, 0.7115, places=4)
        b = self.P("stress", "ddos", "attack_loss_ratio")
        self.assertAlmostEqual(b.mean_diff_A_minus_B, 0.6220, places=4)
        self.assertAlmostEqual(b.ci95_lo, 0.6192, places=4); self.assertAlmostEqual(b.ci95_hi, 0.6248, places=4)
        c = self.cfg.set_index(["link", "scenario", "config"])
        self.assertAlmostEqual(c.loc[("nominal", "ddos", "S5: PPO n sw + ACL"), "attack_loss_ratio_mean"], 0.708390, places=6)
        self.assertAlmostEqual(c.loc[("stress", "ddos", "S5: PPO n sw + ACL"), "attack_loss_ratio_mean"], 0.728875, places=6)
        self.assertAlmostEqual(c.loc[("stress", "ddos", "S1: 5 sw, no ACL"), "attack_loss_ratio_mean"], 0.106920, places=6)

    def test_all_flags_correct(self):
        acl = self.cfg[self.cfg.config.str.contains("ACL") & ~self.cfg.config.str.contains("no ACL") & (self.cfg.scenario == "ddos")]
        self.assertTrue((acl.n_flagged_attack_mean == 5).all() and (acl.n_flagged_attack_std == 0).all())
        self.assertTrue((self.cfg.n_flagged_benign_mean == 0).all())

    def test_delay_cost_microseconds(self):
        exp = {("nominal", "normal"): (15, 6, 25), ("nominal", "ddos"): (20, 14, 26), ("stress", "normal"): (49, -4, 103), ("stress", "ddos"): (36, 1, 71)}
        for (lk, sc), (d, lo, hi) in exp.items():
            r = self.P(lk, sc, "benign_mean_delay_sec")
            self.assertEqual((round(r.mean_diff_A_minus_B * 1e6), round(r.ci95_lo * 1e6), round(r.ci95_hi * 1e6)), (d, lo, hi), (lk, sc))

    def test_single_switch_under_attack_on_thin_links(self):
        r = self.sw[(self.sw.link == "stress") & (self.sw.scenario == "ddos")].set_index("n_active")
        self.assertAlmostEqual(r.loc[1, "benign_delay_sec_mean"] * 1e3, 161.254, places=3)
        self.assertAlmostEqual(r.loc[1, "benign_delay_sec_std"] * 1e3, 24.371, places=3)
        self.assertAlmostEqual(r.loc[1, "benign_loss_ratio_mean"] * 100, 57.99, places=2)
        for n in (2, 3, 4, 5):
            self.assertEqual(r.loc[n, "benign_loss_ratio_mean"], 0.0)
        got = [round(100 * r.loc[n, "attack_loss_ratio_mean"], 1) for n in (1, 2, 3, 4, 5)]
        self.assertEqual(got, [47.2, 49.8, 47.6, 10.7, 10.7])          # the "unexplained detail" in the paper

    def test_table7_delays(self):
        t = {"nominal": {"normal": [0.199, 0.199, 0.193, 0.196, 0.173], "ddos": [0.281, 0.199, 0.193, 0.196, 0.173]},
             "stress": {"normal": [1.084, 1.084, 1.056, 1.001, 0.978], "ddos": [161.254, 1.084, 1.056, 1.001, 0.978]}}
        for lk in t:
            for sc, vals in t[lk].items():
                r = self.sw[(self.sw.link == lk) & (self.sw.scenario == sc)].sort_values("n_active")
                self.assertEqual([round(x * 1e3, 3) for x in r.benign_delay_sec_mean], vals, (lk, sc))

    def test_path_b_counts_equal_path_a_frozen_policy(self):
        a = pd.read_csv(RES / "all_results_v9.csv")
        s5 = a[(a.system == "system5_lstm_xgboost_ppo") & (a.num_devices == 200)].groupby("scenario").mean_active_nodes.mean()
        self.assertEqual({k: int(round(v)) for k, v in s5.items()}, {"critical_health": 5, "ddos": 4, "normal": 3})
        self.assertAlmostEqual(s5["normal"], 3.405, places=3)


class Figures(unittest.TestCase):
    def test_thirteen_figures(self):
        figs = sorted((ROOT / "paper" / "figures").glob("Fig*.png"))
        self.assertEqual(len(figs), 13)
        self.assertEqual([f.name[:5] for f in figs], [f"Fig{i:02d}" for i in range(1, 14)])


@unittest.skipUnless(os.environ.get("RUN_SLOW"), "set RUN_SLOW=1 to re-run scripts/calc.py")
class Reproduce(unittest.TestCase):
    def test_calc_reproduces_tables_exactly(self):
        with tempfile.TemporaryDirectory() as d:
            subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "calc.py"), "--out", d], check=True, capture_output=True)
            for p in sorted(TAB.glob("*")):
                self.assertEqual((pathlib.Path(d) / p.name).read_bytes(), p.read_bytes(), p.name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
