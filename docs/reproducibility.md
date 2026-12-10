# Reproducibility notes

## Repository layout

- `src/pignn_v2g/`, `src/pignn_state/`, and selected top-level modules contain the model, state, graph, physics, accounting, and projection implementation.
- `scripts/training/` contains the recurrent trainer, window-context/reference utilities, and RAM-gated worker supervisor.
- `scripts/evaluation/` contains validation-only evaluation and its supervisor.
- `scripts/comparisons/` contains reconstructed comparator and ablation code.
- `scripts/policies/` contains later reconstructed dispatch and electrical-verification policies.
- `scripts/results/` contains post-processing for saved results.
- `results/frozen_test/` is the frozen 53-window test result package.
- `results/corrected_validation/` contains separate reconstructed corrected-policy validation results.
- `results/consolidated/` contains the master result table and manuscript claim/status records.
- `results/figure_data/` contains 17 normalized CSV data tables. Raster figure images are intentionally absent. `Figure_Data_Index.csv` records bundled supporting files and source provenance.
- `results/tables/` contains the 20 final numerical tables. `Table_Data_Index.csv` identifies each in-repository table, its origin path, row count, and checksum.

## What is and is not included

The figure and table CSVs preserve numerical values and report units, experimental conditions, result origin, verification status, and source references. A reference to a project-workspace source path identifies provenance; it does not mean that source file is included in this Git checkout. The table index's original source paths are also provenance references. See `DATA_AVAILABILITY.md` for the raw-data exclusions and terms.

Original manuscript-reported numbers, frozen-test measurements, corrected-validation results, reconstructed policies/sensitivities, training records, configuration checks, and unavailable results are different evidence classes. Do not merge scopes or interpret `Not comparable`, `Partially verified`, `Not reproduced`, or `Unavailable` as a successful reproduction. The 17 CSVs are figure-data tables, not image assets or digitized plot curves.

The 20,000 registered EV fleet, 5,000 eligible EVs, cluster assignments, ports and session-level state are synthetic or constructed project artifacts, not a measured fleet. ACN observations are input data; expansion to 20,000 vehicles is not equivalent to observing that population. SimBench historical-to-2025 calendar mapping is provisional and is not an observed 2025 feeder trace.

## Environment and data preparation

The saved software environment is listed in `Environment_Version_Verification.csv` and pinned direct dependencies in `requirements.txt`. Prepare Python 3.12 as shown in the repository README. GPU training requires a compatible NVIDIA CUDA driver; CPU operation does not imply equivalence to the recorded GPU environment.

Read `DATA_AVAILABILITY.md` and check current source terms before obtaining any input. This repository does not include raw ACN, CAISO, NSRDB, EPA/CEC, or SimBench source data, generated fleet/session inputs, the original manuscript PDF, or all intermediate graph/window artifacts. No download is automatic. Restore permitted inputs in the project-relative paths expected by the loaders and point `PIGNN_V2G_ROOT` to that data/project root. Retain source versions and hashes and keep synthetic records distinct from observed data.

The project split records 246 training, 44 validation, and 53 frozen-test windows, with excluded windows noted in the source manifest. Do not fit transforms or select checkpoints using frozen-test results. The saved normalization is training-derived. Frozen-test results are already evaluated and must not be used for further tuning.

## Safe reproduction sequence

Run from the repository root only after restoring the required data and reviewing configurations. Make a separate copy if you need to preserve the distributed artifacts. Keep the available-memory launch gate at 2.30 GiB or higher and use one-window workers for training:

```powershell
$env:PIGNN_V2G_ROOT = (Get-Location).Path
python -m pytest tests -q
python scripts/training/training_memory_supervisor.py --max-windows-per-worker 1 --min-available-ram-gib 2.30 --device cuda:0
```

The training supervisor resumes a compatible saved optimizer/model state; it does not initialize training from the frozen final checkpoint. The lower-level worker supports `--date`, `--start`, `--length`, and `--device`, but it should only be given permitted training intervals. Do not use validation or test intervals for optimizer updates.

Validation is separate and must remain gradient-free with frozen weights:

```powershell
$env:PIGNN_V2G_ROOT = (Get-Location).Path
python scripts/evaluation/validation_memory_supervisor.py --min-available-ram-gib 2.30 --device cuda:0
```

The validation supervisor is not a test evaluator. This curated repository preserves final frozen-test outputs but does not include a standalone test-safe execution runner. Do not run the validation worker on test dates or access test data for model selection.

Post-processing scripts can summarize only the records that are available. They cannot recreate missing source observations, original baseline actions, ablation recipes, uncertainty laws, or grid-upgrade engineering data. Use `results/consolidated/Pending_Verification_Register.csv` and `Manuscript_Claim_Verification.csv` to see which claims are incomplete.

## Checkpoints and interpretation

`models/Frozen_PI_GNN_V2G_Checkpoint.pt` is the checkpoint associated with the saved frozen-test evaluation. Confirm it against `configs/Checkpoint_SHA256SUMS.txt`; `configs/Frozen_Test_Configuration.json` records the frozen state and configuration hashes. It reflects one completed training epoch, not a converged model or the manuscript's original executed code.

Frozen test: 53 windows / 5,088 intervals; 46,035 of 229,683 assigned departures met the target (20.0428%), with 35,704 unserved arrivals. Corrected validation: Point 30B.4 is a separate one-day policy evaluation (2025-09-22), 1,941/4,617 departures (42.0403%) and 96/96 native AC convergence. These are not matched checkpoint comparisons. Point 30B.4 voltage violations remain. Point 30B.5's changed-interval native AC run is pending.

Native AC convergence is not equivalent to operational feasibility. Fixed-Q screening and differentiable electrical surrogates are not native AC evidence. Physical emissions, renewable utilization, monetary benefits, and fairness depend on their stated data boundaries and assumptions. The battery calibration validation failed; DEG-3 parameters and pack chemistry remain exploratory. Baselines/ablations are incomplete reconstructions, S7/S8 are not complete, and one training epoch does not show convergence.

## Refreshing repository indexes

After intentional source or result-file changes, update the inventory, audit, and manifest with:

```powershell
python tools/audit_repository.py
python tools/verify_repository_checksums.py
```

The checksum manifest uses `SHA256  relative/path`, excludes `.git` and excludes `SHA256SUMS.txt` itself. The audit script regenerates the repository file inventory and reports expected components and checkpoint provenance. Review all generated changes before committing. Numerical result files should not be edited as part of documentation maintenance.
