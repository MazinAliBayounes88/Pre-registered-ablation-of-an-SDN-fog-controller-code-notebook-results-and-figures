# v9 pre-registration (written BEFORE any v9 result exists; 2026-12-09)

## Status and relation to v8
* v8 (`V8_PREREG.md`, SHA-256 `1448768134d8aa13bf8da1f0929cedd45550c4b2a49bd06f5dcff0a44f1810fb`) is **frozen**; its FULL results are on record and stay in
  the paper's evidence: H1 supported, H2 not supported, **H3 not supported** (S5 better than S7 in 5/12 and than S4 in 2/12 cells), H4 supported, H5 reported.
* v9 is a **superset notebook** with new output files (`*_v9*`, `models/v9`), the same evaluation seeds (1001-1030) and training seeds (>= 20,000).
  It re-runs everything the paper reports and adds the real-timestamp arm. Numbers of v8 and v9 are NOT mixed in one table.
* **Why v9 exists (disclosure).** v8's "temporal" traffic is synthetic (log-AR(1) bursts + a sinusoid): the CICIDS2017 *MachineLearningCSV* files used in v7/v8
  have no Timestamp column, so the LSTM never saw real temporal structure. v9 uses the *GeneratedLabelledFlows* (TrafficLabelling) files, which have one.
  This design was decided AFTER v8's H3 failed. The real-data test below is therefore a **second test of the same question on better data, not an
  independent first test**. The paper must report v8's H3 result next to v9's H3b/H6 result, in the same section, whatever the outcome.

## What is NOT changed (so v9 differs from v8 only where stated)
Flow pool and flow-level detector (MachineLearningCSV, Monday benign + Friday-DDoS, contiguous-block 70/30 split, tau = 0.5), traffic generator streams
(aggregates bit-identical to v7 for the same seed), systems S1-S7, `control_lag = 1`, reward -log10(E*d), PPO hyper-parameters, LSTM architecture
(window 10, LSTM-32), metrics, statistics (paired per scale x scenario, t + Wilcoxon, Holm, dz), `FLOW_TAU`, `EVASION_RHO` grid, wake-energy grid.
**What changes:** the PPO/LSTM training data additionally contain REAL train-day windows (below), so the PPO agents are re-trained (seed 20001) and the
v9 values of H1, H2, H4, H5 can differ slightly from v8's; they are evaluated by the SAME rules as in v8 (copied below) and reported as v9 results.

## Real-timestamp series (fixed in advance; implemented in `real_series.py`)
* Source: CICIDS2017 `GeneratedLabelledFlows` CSVs (Timestamp = flow start). Series = packets/s of BENIGN flows (Total Fwd + Total Backward packets of flows
  that START in the bin), per working day (Friday = morning + both afternoon files, Thursday = both files).
* Timestamp clock: 12-hour without AM/PM -> hours 1..7 are PM (+12 h) when no hour >= 13 occurs in the file. Bin width: 5 s if the timestamps carry seconds,
  else 60 s (native resolution decides, not any result). Run length of a "real" run: 300 intervals (5 s bins) or 60 intervals (60 s bins).
* Day split (no leakage): **train = Monday, Tuesday, Wednesday; test = Thursday, Friday.** Bin values winsorised at the 99th percentile of the train days; each
  window (non-overlapping, mean > 0) is divided by its own mean (mean-1 multiplier, floor 0.05, re-normalised). Evaluation seed s -> test window (s - 1001) mod W;
  training seed s -> train window (s - 20100) mod W. The multiplier modulates only the BENIGN base load (the attack overlay is not modulated), consuming no random numbers.
* Unit of analysis for the real arm = the WINDOW. Seeds sharing a window are averaged before the paired tests (so reused windows are not counted as independent
  evidence). If fewer than 12 test windows exist, H3b and H6 are reported as "underpowered" and no title claim can rest on them.
* If the Timestamp column cannot be found or parsed, the real arm is NOT run, H3b/H6 are reported as NOT TESTED and "Predictive" is removed from the title.

## Hypotheses and decision rules (fixed in advance)
* **H1, H2, H4, H5: rules exactly as in `V8_PREREG.md`** (flow-level benign block <= 0.5 x uniform-70 % in all 4 DDoS cells; aware PPO better in >= 3/4 DDoS cells and
  not significantly worse in the 8 others; median EDP ratio S4/S6 with 95 % CI inside [0.98, 1.02]; energy per delivered benign packet reported).
* **H3 (synthetic AR traffic; v8's test repeated with v9 agents):** unchanged rule; reported as secondary.
* **H3b predictive on REAL traffic (PRIMARY for the title).** Real arm, `control_lag = 1`, 7 systems x 4 scales x 3 scenarios x 30 seeds, `edp_pw`, windows as units:
  S5 (LSTM) better than BOTH S7 (moving average) and S4 (last observed) in >= 9 of 12 cells (Holm p_t < 0.05, direction by mean difference).
  Also reported, with NO decision weight: the same counts with the Holm-corrected Wilcoxon p (`p_wilcoxon_holm`), because EDP is heavy-tailed (one overloaded interval can dominate a run).
* **H6 forecast quality on held-out real days.** Standalone LSTM (trained on train-day windows, 20 epochs, seed 20001) vs the 10-step moving average, one-step-ahead
  MAPE per test window; supported if the median paired difference (LSTM - MA) < 0 and Wilcoxon p < 0.05 over >= 5 windows. Persistence and running mean are reported.
* **TITLE RULE.** The word "Predictive" stays in the title only if H3b AND H6 are both supported. Otherwise it is removed and the LSTM is reported as a negative
  result on both synthetic and real traffic. "Security-aware" refers to the detector-driven mitigation (H1); the PPO is called security-aware only if H2 is supported.
* No other control lag, scale, threshold, window length or architecture is tried. If a hypothesis fails it is reported as failed; no re-tuning to rescue it.

## Report-only evaluations (no decision rule; settings fixed here)
* **Standalone XGBoost** on all numeric features of all eight capture files (identifier columns, Source Port and Timestamp excluded; inf -> NaN -> 0), 150 trees, depth 6,
  learning rate 0.1, hist, seed 20001: split A = random stratified 80/20 (comparable with the literature and the v7 paper's 99.90 %), split B = train Mon-Wed / test Thu-Fri
  (attack families unseen). Both are reported; A must never be cited as generalisation.
* **Standalone LSTM** = H6 table plus the "high-load" classification view (threshold = train-set 80th percentile of the multiplier): accuracy, precision, recall, F1 for LSTM,
  persistence, moving average.
* **PPO decision quality** (exact match / within one node / normalised regret vs the brute-force optimum of its own reward) on uniform loads (1-130 % of fleet capacity) and on
  held-out admitted loads; **closed-form bound** verification against brute force (2,000 loads); **R1** agent variance; **R2** energy calibration (wake sweep); **R3** Path B.

## Known limitations (stated before the run)
* The real series modulates only the aggregate benign level of a synthetic device population; it is "semi-real". Packets are attributed to the flow-start bin (long flows are bursty).
* The multiplier is not capped (only winsorised at the train-day P99 before normalisation): a burst window can exceed the fleet capacity for every system, and a forecaster that smooths
  (moving average, LSTM) can lag an up-ramp that a last-value rule follows. Such overload intervals make EDP heavy-tailed; this is part of the test, not a reason to change it.
* Only two test days exist (Thursday, Friday): few non-overlapping windows, one distribution shift (days differ in attack mix and load). Results may not transfer to other networks.
* Flow detector: same capture days, contiguous-block split -> optimistic; standalone split B is the more honest estimate of generalisation.
* Control lag is a modelling assumption (one interval). Path B has no energy or compute model; its mitigation is a simple ACL.
* The PPO is re-trained for v9, so v8 and v9 headline numbers differ; neither is tuned.
