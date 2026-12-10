# PI-GNN-V2G

Code and selected result artifacts for **Physics-Informed Graph Learning for Scalable and Incentive-Aware Vehicle-to-Grid Dispatch**.

## Scope and interpretation

This repository is a curated reproduction package, not a claim that the reconstructed implementation is the original manuscript source code. It contains the typed graph/model code, state engine, training and validation entry points, selected baseline/ablation and Point 30B policy scripts, the frozen one-epoch checkpoint, and verified result tables. The original data payloads, intermediate caches, raw session records, virtual environment, and per-window training dumps are not included.

The frozen test results and the later corrected validation experiments are stored separately under `results/frozen_test/` and `results/corrected_validation/`. Do not combine them as if they used the same model, policy, population, or evaluation scope. Point 30B.4 is the current fully native-AC-evaluated one-day validation policy; it is a reconstructed inference-time policy, not learned PI-GNN dispatch. Point 30B.5 is schedule-level only and its changed-interval native AC verification remains pending.

## Environment

The recorded environment was Python 3.12.10, PyTorch 2.7.1+cu128, PyTorch Geometric 2.7.0, CUDA runtime 12.8, and an RTX 4060 Laptop GPU. Exact dependency versions are in `requirements.txt`. A CUDA-capable NVIDIA driver/device is required for GPU runs; CPU tests are also available.

Create an environment with Python 3.12, then install the pinned packages:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
```

The PyTorch wheel index is specified in `requirements.txt`. Follow the official PyTorch installation instructions if the platform/driver requires a different compatible CUDA wheel; changing it means the environment no longer exactly matches the recorded run.

## Data preparation

Read [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md) before obtaining or sharing any data. This repository intentionally does **not** redistribute raw ACN session records, CAISO downloads, NSRDB/EPA/CEC data, SimBench database contents, generated 20,000-EV session records, or the original manuscript PDF. Obtain each source independently and comply with its current license/terms. The scripts expect the documented project-relative data layout (for example, `19_EV_Fleet_and_Charging_Infrastructure/`, `20_Dynamic_Heterogeneous_Graph/`, and `18_Connected_Electrical_Network/`). Keep the checkout as `PIGNN_V2G_ROOT` and restore those inputs at the same relative paths (a local junction/symlink to separately stored data is also suitable). No data download runs automatically.

The generated 20,000-EV fleet is synthetic and project-specific. It must be regenerated only from the documented input data and preprocessing configuration; it is not a real observed fleet. Consult [docs/reproducibility.md](docs/reproducibility.md) for sequence, split, and mapping limitations.

## Tests

From the repository root:

```powershell
python -m pytest tests -q
```

The tests cover equation primitives, typed graph/state plumbing, and sparse projection behavior. Dataset-dependent tests require the external data layout and are not represented as passing merely because the code imports.

## Training and evaluation

All training windows are partition-restricted by the graph manifest. Training is exploratory and uses the saved development configuration; it is not a production-trained converged model. With the required local data layout restored, an all-training run can be started as:

```powershell
$env:PIGNN_V2G_ROOT = (Get-Location).Path
python scripts/training/train_generalized_temporal_pignn.py --all-training --device cuda:0
```

The generalized worker also supports `--date`, `--start`, and `--length`; see `python scripts/training/train_generalized_temporal_pignn.py --help`. Never pass validation/test windows to training. The one-window memory supervisor is intended for an existing, internally consistent resumable training state under `27_Temporal_Training/`; it is not seeded automatically from the frozen final checkpoint. The validation-only supervisor is:

```powershell
python scripts/evaluation/validation_memory_supervisor.py --min-available-ram-gib 2.30 --device cuda:0
```

The original frozen checkpoint is `models/Frozen_PI_GNN_V2G_Checkpoint.pt`; verify it against `configs/Checkpoint_SHA256SUMS.txt` before evaluation. Its frozen-test summary is already provided. The validation evaluator in this curated source set is restricted to validation. A complete standalone frozen-test runner is not included; the frozen results are preserved as results, and a fresh test evaluation requires restoring the audited test-safe runner and partition data. Do not use test results for model selection.

## Baselines, policies, and results

`scripts/comparisons/` contains the manuscript comparator reconstructions and ablation runner. Their exact manuscript equivalence is not established; inspect each script/configuration and the accompanying status tables before execution. `scripts/policies/` contains Point 30B.1–30B.5 reconstructed policy/sensitivity code, with Point 30B.5 native AC pending. `scripts/results/` contains extraction and plotting scripts for already-produced artifacts; raw data needed to regenerate every figure/table is not bundled.

The frozen test output reports 53 windows / 5,088 intervals and 20.0428% departure SOC satisfaction over 229,683 assigned departures, with 35,704 unserved arrivals. Point 30B.4 validation reports 42.0403% satisfaction for 1,941 / 4,617 departures on one validation day, 75.54 kWh V2G export, 1.9971% peak reduction against B1, 96/96 native AC convergence, and unresolved pre-existing bus overvoltage. These values are not matched comparisons and must not be presented as such. Full details, units, statuses and scope are in the CSV/JSON files under `results/`.

## Important limitations

- Training completed one epoch; this does not establish convergence or robust generalization.
- Battery degradation coefficients and NMC/graphite pack chemistry are exploratory assumptions; calibration validation failed. They are not experimentally validated EV-pack parameters.
- Prices, incentive payments, carbon factors, and calendar mapping include hypothetical/provisional assumptions. See result provenance before monetary/environmental interpretation.
- Native AC evidence is representative/validation-scope only. The Point 30B.4 one-day run still has bus-voltage violations; zero transformer/branch overload does not establish full network feasibility.
- Renewable injections in the reported experiments are fixed; curtailment/utilization improvement is unavailable where controllable renewable dispatch was not modeled.
- B1–B8 and A1–A6 are incomplete reconstructed experiments; A1 was suspended. Equivalent dispatch among some comparator policies was observed and does not establish distinct learned behavior.
- S7/S8 scenario requirements and full per-EV matched terminal-energy fairness remain incomplete.
- The 17 manuscript figures and reported headline values are reproduction references, not guaranteed targets. See `results/consolidated/Manuscript_Claim_Verification.csv` and `Pending_Verification_Register.csv`.

## License

No open-source license is asserted for this research code or the included checkpoint. Unless a separate license is added by the rights holder, all rights remain with the authors/owners. Third-party datasets retain their own terms; see [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md).

## Figure data and final tables

Normalized numerical source tables for Figures 1–17 are in [`results/figure_data/`](results/figure_data/), with provenance and status in `Figure_Data_Index.csv`. The 20 final numerical tables are in [`results/tables/`](results/tables/). Manuscript-reported values are kept distinct from frozen-test and corrected-validation records; unavailable and non-comparable results remain labeled. No new experiments were run to prepare these tables.
