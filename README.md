# PI-GNN-V2G

Code and selected numerical artifacts for **Physics-Informed Graph Learning for Scalable and Incentive-Aware Vehicle-to-Grid Dispatch**.

## What this repository contains

This is a curated, reconstructed research implementation. It is not represented as the original manuscript's executed source code, and its results do not establish exact numerical reproduction. The repository includes model/state code, training and validation entry points, reconstructed comparator and policy scripts, a frozen checkpoint, selected outputs, 17 figure-wise numerical data tables, and 20 final result tables.

Raster figure images are not included. The figure data CSVs and tables are numerical/source records, not replacement artwork. Figures 1–2 are conceptual and have a separate configuration/workflow context CSV.

## Results map

| Path | Contents | Interpretation |
|---|---|---|
| `results/frozen_test/` | Frozen evaluation, 53 windows / 5,088 intervals | Preserved frozen-test result; never use for tuning or model selection |
| `results/corrected_validation/` | Corrected Point 30B validation outputs | Separate reconstructed validation policies; not matched to the learned checkpoint unless a file explicitly says so |
| `results/consolidated/` | Master result table, claim verification, final candidate and pending registers | Cross-stage consolidation with scope/status retained |
| `results/figure_data/` | `Figure_01_Data.csv`–`Figure_17_Data.csv`, index and context table | Manuscript values and available results with origins, conditions, units, status, and references |
| `results/tables/` | `Table_01_...csv`–`Table_20_...csv`, index | Final numerical tables; copied from the project result package |

Read the index and CSV status columns before interpreting any number. Original manuscript values are reported values, not independently reproduced measurements. Frozen-test, corrected-validation, reconstructed-policy, sensitivity, training, and unavailable entries remain distinguished. Non-comparable results are not evidence of improvement.

Selected scope examples: the frozen test reports 46,035 satisfied departures out of 229,683 assigned departures (20.0428%) and 35,704 unserved arrivals. Point 30B.4 is a separate one-day corrected validation policy with 1,941/4,617 departures satisfied (42.0403%), 75.54 kWh V2G export, 1.9971% peak reduction against its B1 comparison, and 96/96 native AC convergence. The corrected validation still has voltage violations. These results are not a matched comparison. Point 30B.5's changed-schedule native AC verification is pending.

## Data availability and licensing

Read [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md) before retrieving or sharing data. Raw ACN sessions, CAISO downloads, NSRDB/EPA/CEC source files, SimBench database contents, the generated 20,000-EV session data, and the original manuscript PDF are not included. Do not infer redistribution rights from the presence of derived aggregate result tables. Follow each source's current terms and attribution requirements. The project-generated 20,000-EV fleet is synthetic, not a measured population.

The repository has no general open-source license grant for its research code or included checkpoint. Rights remain with their owners unless a separate license is provided.

## Recorded software environment

The recorded development environment used Python 3.12.10, PyTorch 2.7.1+cu128, PyTorch Geometric 2.7.0, CUDA runtime 12.8, and an RTX 4060 Laptop GPU. See `requirements.txt` and `Environment_Version_Verification.csv` for package details and verification provenance.

For a compatible Python 3.12 environment:

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m pip install -e .
```

The pinned PyTorch CUDA wheel requires a compatible NVIDIA driver. A CPU-only environment can run the included lightweight tests, but it is not the recorded GPU configuration.

## Restoring data

No download runs automatically. Use only sources and terms documented in [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md). Restore permitted local data in the project-relative layout expected by the loaders (including the documented fleet/infrastructure, graph, and electrical-network directories), or set `PIGNN_V2G_ROOT` to the compatible data/project root. Keep raw observations, synthetic fleet records, and mapped profiles clearly distinguished. The calendar mapping from historical SimBench profiles to 2025 is provisional, not measured 2025 feeder data.

Preprocessing is data-dependent and does not reconstruct missing original manuscript inputs. Do not use frozen-test records to fit normalization, tune policies, choose checkpoints, or train.

## Reproduction entry points

Run commands from the repository root after restoring the required data and inspecting the relevant configuration. These commands can modify local output/checkpoint files; make a separate working copy first if preserving the distributed artifact state matters.

Lightweight tests:

```powershell
python -m pytest tests -q
```

Memory-gated training uses a one-window worker supervisor and the project's 2.30 GiB available-RAM launch gate:

```powershell
$env:PIGNN_V2G_ROOT = (Get-Location).Path
python scripts/training/training_memory_supervisor.py --max-windows-per-worker 1 --min-available-ram-gib 2.30 --device cuda:0
```

The supervisor resumes only a compatible existing training state; it does not seed training from the frozen final checkpoint. Read its status/checkpoint requirements before use. The lower-level worker supports `--date`, `--start`, `--length`, and `--device`; use only the permitted training partition for optimization.

Validation uses the saved frozen checkpoint without optimizer updates. It requires the validation context data and writes results under the configured validation output directory:

```powershell
$env:PIGNN_V2G_ROOT = (Get-Location).Path
python scripts/evaluation/validation_memory_supervisor.py --min-available-ram-gib 2.30 --device cuda:0
```

The repository preserves frozen-test results but does **not** include a standalone test-evaluation runner. Do not treat the validation supervisor as a test runner or access test data for model selection. A fresh test run requires the separately audited test-safe evaluator and frozen protocol.

Result post-processing scripts are in `scripts/results/`. They operate on available saved outputs; they cannot regenerate source datasets or missing experiments. B1–B8 and A1–A6 are reconstructed/incomplete to varying degrees; inspect `results/consolidated/Pending_Verification_Register.csv` and `Manuscript_Claim_Verification.csv` before making comparisons.

## Reproducibility and known limitations

- Training completed one epoch; convergence and robust generalization are not established.
- Battery degradation coefficients, NMC/graphite chemistry, temperatures, tariffs and some incentive/economic settings are exploratory or hypothetical. Battery calibration validation failed.
- Native AC evidence is limited to saved representative/validation scopes. Convergence is not equivalent to operational feasibility; Point 30B.4 voltage violations remain.
- Renewable injections are fixed where reported; renewable injection alone does not establish renewable utilization or curtailment improvement.
- Matched individual terminal-energy-adjusted benefit/fairness accounting is incomplete. Monetary comparisons must account for service and terminal battery energy.
- S7/S8, several baselines/ablations, multi-epoch convergence, uncertainty response, individual high-adoption service and engineering-grade grid upgrade studies are incomplete or unavailable.
- Manuscript headline values are comparison references, not targets to force. See the result indexes and claim verification records for exact scope and status.

## Integrity

`SHA256SUMS.txt` covers repository payload and control documents other than itself, excludes `.git`, and follows the two-space `hash  relative/path` format. Verify or regenerate it with:

```powershell
python tools/verify_repository_checksums.py
```

To refresh the repository inventory, audit summary, and checksum manifest after intentional file changes:

```powershell
python tools/audit_repository.py
```

The audit also checks checkpoint/configuration provenance and expected repository components. Review its output before committing.
