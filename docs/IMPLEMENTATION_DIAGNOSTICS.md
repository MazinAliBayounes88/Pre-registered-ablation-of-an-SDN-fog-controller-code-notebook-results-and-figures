# Implementation diagnostics: calibration and deployment issues met while building the study

This is a cleaned version of the "Complete Diagnostic Log for Implementation Issues". It documents problems that were found and fixed
**during development** of the framework (Path A = trace-driven simulator, Path B = ns-3 / OpenFlow validation).

**Status.** This log is *not* part of the IEEE Access manuscript (v9). It was written for an earlier draft of the paper that had a
"Section III-G" and two tables (Tables III and IV) which summarised these items. The v9 manuscript has no Section III-G and its
Tables 3 and 4 are different tables (hypotheses; energy results), so the original wording ("the issues in Tables III and IV in
Section III-G") would point at nothing and is not used here. Where an item can be checked in the code shipped in this repository, the file is named.

**What was edited relative to the pasted text** (wording only; no facts changed): item A.1-2 was garbled and has been rewritten from
what `code/lstm_predictor.py` does; item A.2-2 contained the sentence "Direct calls to the `AppManager.run_apps()` function are not allowed",
which contradicts the fix that was actually used (calling `AppManager.run_apps()` directly) and has been replaced by the fix as the earlier
draft's Table IV states it; first-person phrasing ("from what I know") was removed; numbers and file names were kept.

**What can and cannot be re-checked from this repository.**
Path A items (A.1) leave visible traces in the shipped code (constants and design notes), listed per item below.
Path B items A.2-1 to A.2-3 (Ryu / os-ken / external controller) belong to an abandoned route; the v9 notebook contains only the final route
(ns-3.40 + OFSwitch13 5.2.3, internal controller, C++ scenario), so those three items are history and cannot be re-run from this repository.

## Summary table

| # | Path | Symptom | Diagnosis | Fix | Where to see it |
|---|---|---|---|---|---|
| A.1-1 | A | PPO always switched on all 5 nodes | Training loads covered too narrow a range; fixed overload penalty dominated the energy term; entropy coefficient was 0 | Training loads drawn uniformly from 5 % to 130 % of fleet capacity; reward weights rebalanced; `ent_coef = 0.02` | `code/ppo_orchestrator.py`: `PPO_HYPERPARAMS`, `OVERLOAD_PENALTY`, load range in the environment's reset |
| A.1-2 | A | LSTM returned (almost) the same value for every input | Normalisation used in training was applied wrongly when a saved model was reloaded | Predict a scale-free ratio (next value divided by the window mean) so no global scale is needed | `code/lstm_predictor.py`: window normalisation and `target_ratio` |
| A.1-3 | A | Interval threat scorer detected almost no attacks at 50 devices | Per-device packet-rate features were calibrated for 100 devices and stayed below the decision threshold | Added bandwidth-utilisation-ratio features | `code/xgboost_threat_scorer.py`: design note in the feature function |
| A.1-4 | A | Same scorer failed at 200 to 400 devices (F1 near 0) | Utilisation saturates near the bandwidth cap for benign and attack traffic alike, so the ratio no longer separates them | Use both features (per-device rate and utilisation ratio) and train over all four fleet sizes together | same file; training over device counts and bandwidth values |
| A.1-5 | A | Every system overloaded at 200 to 400 devices | Node capacity of 5,000 pps came from a small-scale test and was too low once load scaled with fleet size | Capacity raised to 20,000 pps per node | `NODE_CAPACITY_PPS = 20000` in `code/experiment_runner.py` and `code/train_models.py` |
| A.1-6 | A | Threat detection degraded silently after A.1-5 | Scorer was trained for 100 Mbit/s links but evaluated at 1,000 Mbit/s, so feature distributions differed | Retrained at the bandwidth used in the experiments (1,000 Mbit/s) | `FIXED_BANDWIDTH_MBPS = 1000` in `code/train_models.py` |
| A.2-1 | B | `ryu-manager` not found after installing Ryu | Ryu upstream is unmaintained and its dependency `eventlet` is incompatible with current Python | Switched to `os-ken`, the OpenStack fork with an OpenFlow 1.3 controller framework | history only |
| A.2-2 | B | `os-ken` installed but its manager command was missing | The package published on PyPI has no console-script entry point (a packaging fault, not a configuration fault) | Called `AppManager.run_apps()` from Python directly instead of using the console script | history only |
| A.2-3 | B | Simulation never finished with an external controller (`OFSwitch13ExternalHelper`) | Colab's sandbox does not allow access to the Linux TAP device `/dev/net/tun`, which the external-controller link needs | Switched to `OFSwitch13InternalHelper` (controller inside ns-3) | history only |
| A.2-4 | B | Whole Python kernel crashed, with no Python exception | Four fresh attempts crashed at the same line, `OFSwitch13InternalHelper::CreateOpenFlowChannels()`; a minimal case (1 switch, 2 devices) crashed too, so topology size was ruled out. OFSwitch13 documents C++ use only; the cause was judged to be a clash between the module's object management and the `cppyy` Python binding layer | Scenario rewritten in C++ (`pathb_scenario.cc`); Python only launches the compiled program | header comment of `code/pathb_ns3/pathb_scenario.cc`; launcher `code/run_pathb_v8.py` |
| A.2-5 | B | ns-3 reported "Program not found" | The 14 KB source file had been copied only partially (one byte arrived) | File re-written with a size check so a truncated copy cannot pass unnoticed | history only (the v9 notebook writes the scenario files with `%%writefile` in cell 133 and a wrapper in cell 137; it contains no size check for them) |
| A.2-6 | B | "Program not found" persisted with a correct file | ns-3's CMake build scans `scratch/` only when `./ns3 configure` runs, and configure had run before the file was fixed | Run `./ns3 configure` after fixing the file | notebook cell 137 |

## A.1 Path A: calibration issues

1. **PPO degenerate policy.** The first trained PPO always chose to turn on all five nodes, i.e. it ignored the energy part of the reward.
   Diagnosis: the training loads were too narrow for the agent ever to meet a state where consolidating would pay; the fixed overload penalty
   outweighed the energy term; the entropy coefficient was zero, which prevented exploration. Fix: loads drawn from 5 % to 130 % of fleet capacity,
   rebalanced reward weights, entropy coefficient 0.02. (Final values in the code: `ent_coef=0.02`, `OVERLOAD_PENALTY = 8.0`.)
2. **LSTM frozen predictions.** The forecaster output was essentially constant whatever the input. Cause: the normalisation fitted at training time was applied
   incorrectly when a saved model was reloaded. Fix: the network is trained on windows divided by their own mean and predicts the next value as a ratio of that mean,
   so no global scale has to be stored (`lstm_predictor.py`, window length 10).
3. and 4. **Threat scorer fails at some fleet sizes (two rounds).** At 50 devices the detection rate was near zero because per-device packet-rate features were calibrated for
   100 devices and were too small to cross the threshold. Adding a bandwidth-utilisation ratio fixed that but failed at 200 to 400 devices, where utilisation sits near
   the cap for benign and attack traffic alike and the feature stops discriminating (F1 near zero). Final design: both features together, trained jointly over all four fleet sizes.
5. **Universal overload at large scale.** All set-ups overloaded at 200 to 400 devices. The 5,000 pps node capacity had been chosen in a small test and was too low once load grew with the fleet.
   Fix: 20,000 pps per node.
6. **Silent degradation of threat detection after the rescaling.** After item 5 the scorer got worse. Cause: it had been trained for 100 Mbit/s links but the experiments ran at 1,000 Mbit/s,
   so feature distributions at run time differed from those at training time. Fix: retrain at the bandwidth used in the experiments.

## A.2 Path B: OpenFlow validation obstacles

1. **Ryu installation.** Ryu installed, but `ryu-manager` could not be found. The upstream repository is no longer maintained, and an incompatibility between Ryu's dependency `eventlet` and current Python versions is reported.
   Fix: use `os-ken`, the OpenStack fork, which offers an OpenFlow 1.3 controller framework with a compatible API.
2. **`os-ken` manager command missing.** `os-ken` installed but its manager command was not found. Inspection of the wheel published on PyPI showed no console-script entry point: a distribution fault, not a configuration fault.
   Fix: call `AppManager.run_apps()` directly from Python. (The pasted text said the opposite here; see the note at the top.)
3. **External controller.** With an `os-ken` controller running and `OFSwitch13ExternalHelper`, ns-3 built the topology but hung while creating channels. Cause: the Colab sandbox does not give access to `/dev/net/tun`,
   which the link between the simulation and an external process needs. Fix: `OFSwitch13InternalHelper`, the controller inside ns-3.
4. **Deterministic kernel crash.** After switching to the internal controller, a run started from Python crashed the whole kernel without any Python exception. Four independent fresh attempts produced runtime crash logs
   naming `ofswitch13` and the same line, `OFSwitch13InternalHelper::CreateOpenFlowChannels()`. A minimal case with one switch and two devices crashed as well, so topology size was ruled out. Because OFSwitch13's documentation and examples are C++ only,
   the fault was attributed to an incompatibility between the module's object management and the `cppyy` binding layer, not to the experiment code. Fix: the scenario was rewritten in C++, the use ns-3 officially supports (the v9 paper does not mention the C++ rewrite; its Section VII describes only the resulting set-up);
   Python now only starts the compiled program with the Path A decision as command-line arguments.
5. **Truncated source file.** ns-3 said the program was not found. A manual size check showed the file should be about 14 KB but only one byte had arrived in the copy. Fix: file re-written, with a size check so truncation cannot go unnoticed.
6. **"Program not found" with a correct file.** ns-3's CMake-based build looks at `scratch/` only when `./ns3 configure` is run, not on every build or run, and configure had been run before the file was corrected.
   Fix: run `./ns3 configure` after fixing the file. **A second cause, found later and recorded in notebook cell 137:** the `scratch/CMakeLists.txt` of ns-3.40 creates a build target only for a `.cc` file whose own text contains `main(`, and it does not follow `#include`.
   `pathb_scenario_acl.cc` is a three-line wrapper that defines `PATHB_ENABLE_ACL` and includes `pathb_scenario.cc`, so it needs a comment containing `main(` (it has one) or no target is created.

## Extra build notes from the notebook (not in the original log)

* BOFUSS (the OpenFlow switch library that OFSwitch13 downloads and builds) re-declares `strlcpy()`; on a system whose glibc is 2.38 or newer the build fails until that declaration is removed from `build/include/bofuss/util.h` (notebook cells 122 and 125).
* OFSwitch13 **5.2.3** is required for ns-3.40: version 5.2.2 supports ns-3.39 at most (notebook cell 116).
* A full ns-3 build takes about 45 to 60 minutes on Colab (notebook cell 121); the notebook backs the built tree up to Drive so that a reset runtime does not repeat it.
