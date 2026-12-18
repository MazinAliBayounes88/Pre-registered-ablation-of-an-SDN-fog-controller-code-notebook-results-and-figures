# paper/

The manuscript itself is not part of this repository (it is under review; add a preprint link here when there is one).

## Figures

`figures/` holds the 13 figures of the manuscript as PNG, named by the manuscript's figure numbers. They are byte-identical to the images embedded in the manuscript file they were taken from.

| File | Manuscript figure |
|---|---|
| `Fig01_framework.png` | Fig. 1, architecture of the controller and the two evaluation paths |
| `Fig02_experimental_design.png` | Fig. 2, experimental design: the eight system variants; the pre-registration, data, sweeps and tests |
| `Fig03_closed_form_bound.png` | Fig. 3, closed-form node-activation bound |
| `Fig04_detector_evaluation.png` | Fig. 4, detector evaluation (random split against split by day) |
| `Fig05_energy_vs_round_robin.png` | Fig. 5, energy change against round-robin |
| `Fig06_energy_delay_product.png` | Fig. 6, packet-weighted energy-delay product against fleet size |
| `Fig07_mitigation.png` | Fig. 7, mitigation (flow-level against uniform-70) |
| `Fig08_learned_policy.png` | Fig. 8, the learned policy (decision quality, H2, H4) |
| `Fig09_lstm_effect.png` | Fig. 9, effect of the LSTM forecaster on EDP (synthetic AR and real traffic) |
| `Fig10_forecast_error.png` | Fig. 10, forecast error |
| `Fig11_energy_model_sensitivity.png` | Fig. 11, sensitivity to the energy model |
| `Fig12_pathb_setup.png` | Fig. 12, Path B set-up |
| `Fig13_pathb_results.png` | Fig. 13, Path B results |

## `scripts_reference/` (reference only, not runnable as shipped)

These are the scripts that drew the figures (`fig_schematic.py`, `fig_results1.py`, `fig_results2.py`, `fig_pathb.py`), the shared helper `figpre.py` and `mktables.py` (LaTeX tables from `results/tables/`).
They are kept so that the drawing code can be inspected. They are **not** runnable from this repository as they stand: their absolute paths were replaced by the placeholders `<WORKING_FOLDER>` (a folder holding `data/` = `results/tables/` and `figs/`) and `<REPO>` (this repository), and `figpre.py` loads a plotting-style helper that is not included.
The input tables they read are in `results/tables/`; `fig_pathb.py` read two hand-typed Path B tables that were transcribed from the notebook output, and the values in `results/pathb/*.csv` agree with those to rounding (checked when the repository was assembled: delays identical, loss percentages within 0.03 percentage points).
The script file names inside (`fig04_energy` and so on) are the working names used while drawing; the manuscript numbering is the one in the table above.
