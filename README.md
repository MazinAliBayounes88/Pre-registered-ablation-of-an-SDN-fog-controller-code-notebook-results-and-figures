# Pre-registered ablation of an SDN-fog controller: code, notebook, results and figures

Repository for the paper **"Energy-Efficient and Security-Aware SDN-Fog Load Balancing: A Pre-Registered Ablation Study with a Closed-Form Node-Activation Bound and OpenFlow Validation"** (Mazin Ali Bayounes and Abdullah Marish Ali, King Abdulaziz University; manuscript prepared for IEEE Access).

The study builds an SDN-fog controller from three learned parts (a gradient-boosted flow detector, an LSTM load forecaster and a PPO agent that sets the number of active fog nodes) and compares **eight system variants** in a trace-driven simulator (**Path A**), 30 seeds each. Every hypothesis, test and the rule for naming the paper were written down and hash-stamped **before** the final runs (`docs/V9_PREREG.md`). A second path (**Path B**) installs the mitigation as OpenFlow rules in ns-3.40 with OFSwitch13.

## Read this first

* **Energy is modelled, not measured.** All energy figures come from a linear power model with nominal constants.
* **Path A is a simulator.** Load is synthetic or semi-real (the real arm modulates only the benign level of a synthetic device population, on two test days = 16 windows). The attack is one family (DDoS). The in-loop detector is evaluated on the same capture days it was trained on, so it is optimistic; the split-by-day standalone XGBoost (recall 0.282 on unseen attack families) is the honest generalisation number.
* **Path B is a partial validation.** No energy or learning model, precomputed detector flags, an assumed 2.0 s control delay, switch counts fixed at the Path A values, and no inter-switch links. It shows that the mitigation can be installed as OpenFlow rules and what consolidating onto one switch costs; it does not validate the energy savings.
* **Trained PPO / LSTM weights were not archived.** Reproducing Path A means retraining, which gives a reproduction and not the same agents (at 100 devices, agents trained with different seeds differ widely).
* **No CICIDS2017 data is included.** The two data sources used are third-party mirrors that were not compared with the official files (`docs/DATA_LINKS.md`).
* **Negative results are reported as they are.** Four of the seven hypotheses (H2, H3, H3b, H6) came out "not supported"; the paper groups them as two failed claims (the threat-aware agent and the LSTM forecaster). The word "predictive" was removed from the title by the pre-registered rule, and nothing was tuned to rescue any of them.
* **Path B result tables are parsed from text the notebook printed**, not from the raw per-run files, which were not kept (`results/pathb/README.md`).
* **Nothing was re-run to build this repository.** The notebook was not executed, no model was retrained and ns-3 was not built. What was checked is listed under "Verification status".

## What the paper found (checked against the shipped files)

| | Pre-registered rule | Observed | Verdict |
|---|---|---|---|
| H1 selective mitigation | Flow-level benign block <= 0.5 x uniform-70 in all 4 DDoS cells | 2.4e-7 against 0.617 to 0.675 in 4/4 DDoS cells | Supported |
| H2 threat-aware PPO | Better in >= 3/4 DDoS cells, not significantly worse in the 8 others | Better in 1/4 DDoS cells; significantly worse in 2/8 others | Not supported |
| H3 forecaster, synthetic AR traffic | S5 better than S7 and S4 in >= 9/12 cells and lower error | S5 < S7 in 2/12, S5 < S4 in 4/12; error 28.30 % against 32.97 % | Not supported |
| H3b forecaster, real traffic | As H3, plus H6 supported and >= 12 windows | S5 < S7 in 0/12, S5 < S4 in 3/12; 16 windows | Not supported |
| H4 PPO against closed form | Median EDP ratio S4/S6, 95 % CI inside [0.98, 1.02] | Median 1.000, CI [1.000, 1.000] | Supported |
| H5 energy per benign packet | Reported | Mean -34.1 % (range -68.6 to 0) for S4 against S1 | Reported |
| H6 forecast on held-out days | Median paired LSTM - MA error < 0, Wilcoxon p < 0.05, >= 5 windows | LSTM 165.7 % against MA 133.0 %; p = 3.1e-5 | Not supported |
| Title rule | "Predictive" stays only if H3b and H6 hold | Neither holds | Word removed |

Other headline numbers (all in `results/`, all asserted in `tests/test_repo.py`):

* Consolidating nodes (detector + PPO, S4) saves **30.5 %** of fleet energy against round-robin: 62.2 % at 50 devices, 43.2 % at 100, 21.0 % at 200, 14.1 % at 400.
* The derived closed-form node-activation rule agrees with brute force on **99.95 %** of 2,000 loads; a minimum-feasible-nodes rule agrees on 20.3 %.
* Flow-level blocking admits 1.31 % of attack traffic in DDoS runs and blocks about 2e-7 of benign traffic (uniform-70: 0.617 to 0.675).
* Standalone 79-feature XGBoost: random 80/20 split F1 0.9978; split by day (unseen attack families) recall 0.282, F1 0.439.
* PPO picks the brute-force optimum on 97.9 % of 3,000 held-out admitted loads (threat-blind agent 98.2 %).
* Path B: the ACL drops 70.8 % (nominal links) and 72.9 % (stress links) of attack packets with zero benign loss; one active switch under a 10 Mbit/s DDoS gives 161 ms benign delay and 58.0 % benign loss.

## Layout

```
README.md                  this file
CITATION.cff               how to cite (fill in the TODO lines)
LICENSE_CHOICE.md          licence NOT chosen; options and caveats
MANIFEST.sha256            SHA-256 of every shipped file (make verify)
Makefile                   make test | verify | reanalyze | parse-pathb | all-checks
requirements.txt           versions recorded by the notebook;  requirements-checks.txt = what the checks need
notebooks/
  SDN_Fog_Framework_v9.ipynb   the Colab notebook, exactly as it was run (with its outputs)
code/                      the 23 Python modules written by the notebook (%%writefile cells), unchanged
  pathb_ns3/                 ns-3 scenario (C++): pathb_scenario.cc and the ACL build wrapper
docs/
  V9_PREREG.md               the pre-registration (SHA-256 below)
  DATA_LINKS.md              datasets: sources, status of links, what is not included
  IMPLEMENTATION_DIAGNOSTICS.md   calibration / deployment problems met during development and how they were fixed
  NS3_SETUP.md               how Path B's ns-3 + OFSwitch13 build was made
results/
  frozen_v9/                 the FULL v9 result files (43) + SNAPSHOT_MANIFEST.json (SHA-256 each)
  tables/                    tables and nums.json that the paper is computed from
  pathb/                     Path B results parsed from the notebook's printed output
paper/
  figures/                   the 13 figures of the manuscript (PNG)
  scripts_reference/         figure scripts, for inspection only (not runnable here)
scripts/
  calc.py                    recompute every table from results/frozen_v9
  parse_pathb_log.py         parse the Path B printout into CSV
tests/test_repo.py           28 checks of the numbers against the files
.github/workflows/tests.yml  CI (written, NOT yet run on GitHub)
```

## Check the shipped numbers without running any experiment

```bash
pip install -r requirements-checks.txt       # numpy, pandas, scipy
make verify        # every file against MANIFEST.sha256
make test          # 28 checks of the paper's numbers against the shipped result files (seconds)
make reanalyze     # recompute all tables from results/frozen_v9 and compare byte for byte (about a minute)
```

## Re-run the experiments (Google Colab)

The notebook is written for Colab (the shipped run used a GPU runtime) with Google Drive as storage, under `/content/drive/MyDrive/SDN_Fog_Thesis`. Run it top to bottom; it is resumable (finished sweeps and trained models are re-used).

1. **Warning about cell 3.** Cell 3 is `!rm -rf /content/drive`. Run it **only** in a fresh runtime **before** the mount cell (cell 4). If Google Drive is already mounted, **skip it**: removing the mount point while Drive is mounted can delete files in your Drive. The notebook is shipped unmodified, so this cell is still there.
2. Cell 4 mounts Drive (you approve it in your own Colab session) and installs Path A dependencies. Cell 6 is the only configuration cell (`QUICK = True` is a dry run with tiny budgets, written to `*_v9_quick` files; `False` is the full run).
3. Cell 8 writes `V9_PREREG.md` and cell 9 prints its SHA-256, which must be `a7bd4d3ebf4521552fa2d398246cde96a5449c3fa0b64ce6ee52b2a532b020b7`.
4. **Data (cells 10 to 17 and 83 to 90).** You must provide CICIDS2017 yourself; see `docs/DATA_LINKS.md`. The notebook's own download steps need a Kaggle login and use third-party mirrors.
5. Cells 18 to 80 write the modules (same as `code/`); cells 91 to 111 train the models, run the full sweeps (about 9,960 synthetic-arm runs and 2,520 real-arm runs), the hypothesis evaluation, the robustness studies and the figures.
6. Path B (cells 112 to 141) builds ns-3.40 + OFSwitch13 5.2.3 (45 to 60 minutes) and runs the ns-3 scenarios; see `docs/NS3_SETUP.md`. Cell 139 is the Path B run that produced the results shipped here (it uses the frozen Path A switch counts instead of retraining). **Cell 140 shows an interrupted attempt (`KeyboardInterrupt`; its execution count, 103, is lower than cell 139's, 106, so it ran before it). That is in the shipped outputs and is not an error in the repository.**
7. Cells 142 to 146 package the results and take the snapshot that `results/frozen_v9/` comes from.

How long a full re-run takes was not recorded; the notebook says only that the sweeps can be resumed after any interruption. Re-trained agents will not reproduce the shipped Path A numbers exactly.

## Pre-registration

`docs/V9_PREREG.md` was written before any v9 result existed. Its SHA-256 is

```
a7bd4d3ebf4521552fa2d398246cde96a5449c3fa0b64ce6ee52b2a532b020b7
```

(`sha256sum docs/V9_PREREG.md`). v9 re-ran v8 with an added real-timestamp arm; the pre-registration discloses that this design was decided **after** v8's H3 failed, so the real-data test is a second test of the same question, not an independent first test. The hash of the earlier v8 pre-registration, quoted inside it, is for a file that is not in this repository.

## Verification status

Done when this repository was assembled:

* Every file in `results/frozen_v9/` matches `SNAPSHOT_MANIFEST.json` (SHA-256 and size); the pre-registration matches the hash in the paper.
* `scripts/calc.py` recomputes all 17 tables and `nums.json` from `results/frozen_v9/results/` and the output is **byte-identical** to `results/tables/`.
* 28 checks in `tests/test_repo.py` pass. They assert the headline numbers above, the hypothesis counts, the Path B numbers (Table 7, confidence intervals, ACL results) and that no e-mail address or token is in any text file.
* The 13 figures are byte-identical to the images in the manuscript file they were taken from.
* Each of the 23 Python modules in `code/` and the scenario file `pathb_scenario.cc` is identical to the notebook cell that wrote it (the ACL wrapper is the v9 version from notebook cell 137), and all Python files compile.

Not done:

* The notebook was **not re-run**; no model was retrained; ns-3 and OFSwitch13 were **not built**.
* The GitHub Actions workflow has not been run on GitHub.
* No independent person has tried to reproduce anything from this repository.
* The Path B tables rest on the notebook's printed text; the raw Path B files are not available.

## Citation and licence

See `CITATION.cff` (two TODO lines to fill in) and `LICENSE_CHOICE.md`. **No licence has been chosen**: without a `LICENSE` file the default is "all rights reserved". If you use CICIDS2017, cite its original publication and follow its terms (`docs/DATA_LINKS.md`).
