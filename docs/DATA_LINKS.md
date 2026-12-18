# Data: what is used, where it comes from, what is not in this repository

**This repository contains no CICIDS2017 data and no trained model weights.** Nothing was downloaded to build it.

## The dataset

CICIDS2017 (Canadian Institute for Cybersecurity, University of New Brunswick). Original publication: Sharafaldin, Lashkari and Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization", ICISSP 2018.
Official page: <https://www.unb.ca/cic/datasets/ids-2017.html>. Licence and terms are the dataset owner's; read them there before use.

The study uses two forms of it:

| Use in the study | Files | Where the notebook gets them |
|---|---|---|
| Flow pool and flow-level detector; standalone XGBoost | `MachineLearningCSV` (8 CSV files, Monday to Friday) | Notebook cell 12 downloads a **Kaggle mirror** (`kagglehub`, dataset id `chethuhn/network-intrusion-dataset`) into `.../data/raw_cicids2017`. Requires a Kaggle login in your own Colab. |
| Real-timestamp benign-load series (H3b, H6) | `GeneratedLabelledFlows` / `TrafficLabelling` CSVs, which have a `Timestamp` column | Cells 84 to 87 read a **Hugging Face copy**, dataset `bvsam/cic-ids-2017`, config `traffic_labels`, and write one CSV per day under `.../data/raw_cicids2017_ts/TrafficLabelling_from_HF`. Cell 88 looks for the files under `.../data/raw_cicids2017_ts` and, if they are missing, tries two download addresses for `GeneratedLabelledFlows.zip` |

## Status of these links (be honest about them)

* The Kaggle and Hugging Face copies are third-party mirrors. **They were not compared byte-for-byte with the official files.** The paper says so (Appendix A) and so does this file. For a citation or a re-run you should prefer the official page above.
* Both download addresses that notebook cell 88 tries for `GeneratedLabelledFlows.zip` are marked UNVERIFIED in the notebook itself. If they fail, download the zip from the official page above and unzip it under `.../data/raw_cicids2017_ts`, as the notebook's own message says.
* The Hugging Face copy that was actually used is recorded in `results/frozen_v9/data/raw_cicids2017_ts/TrafficLabelling_from_HF/SOURCE.txt` (row counts per day).
* **Timestamp clock.** The original files carry a 12-hour clock without AM/PM, and the pre-registered rule says: if no hour of 13 or more occurs in a file, hours 1 to 7 are PM. In the Hugging Face copy that was used the hours run from 11 to 20 in every file (24-hour clock, stored as UTC), so the rule did not trigger and no correction was applied. This clock was **not compared with the official files**, as the paper's Appendix A states.

## What is not archived

* Trained PPO agents and LSTM forecasters (weights). **Reproducing the Path A numbers means retraining**, and retraining will not give bit-identical weights. The archived intermediate artefacts are the flow pool, the detector, the PPO transition data and the real-series bank described in the paper (Appendix A); they are not in this repository either, only their metadata files (`results/frozen_v9/models/v9/*/…_meta.json`).
* Raw per-run Path B result files (written to Drive by the notebook, not part of the result snapshot). What survives is the text the notebook printed; `results/pathb/` is parsed from that text (see `results/pathb/README.md`).
* The raw CICIDS2017 files themselves.

## Citation

If you use the dataset, cite the original publication above and follow the terms on the official page. If you use this study, see `CITATION.cff`.
