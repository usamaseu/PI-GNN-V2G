# Reproducibility notes

## Included source paths

- `src/pignn_v2g/`: equation/model/graph/data-loader utilities from the Point 22 implementation.
- `src/pignn_state/`: individual EV state engine.
- `src/`: mask-aware typed model, sparse projection, differentiable native power-flow and objective modules.
- `scripts/training/`: recurrent/generalized training, training-window context/reference builder and one-window supervisor.
- `scripts/evaluation/`: validation-only evaluator and supervisor.
- `scripts/comparisons/`: reconstructed baseline and ablation code.
- `scripts/policies/`: later inference-time dispatch policy and electrical verification code.
- `scripts/results/`: result extraction/figure post-processing.

## Data and time mapping

The fleet of 20,000 registered EVs, 5,000 V2G-eligible EVs, 200 clusters, 200 logical stations, 2,000 ports and session-level state are synthetic or constructed project artifacts, not a measured fleet. ACN observations are source data; derived session profiles and expanded populations are not equivalent to a real 20,000-vehicle deployment. The SimBench calendar-to-2025 mapping is provisional (the documented workflow uses a historical month/day profile mapping), not an observed 2025 feeder trace.

The train/validation/frozen-test windows are defined by the graph manifest. Reported totals are split-specific. The frozen test aggregate is preserved under `results/frozen_test/`; corrected Point 30B validation is a separate reconstructed policy result under `results/corrected_validation/`.

## Checkpoint provenance

`models/Frozen_PI_GNN_V2G_Checkpoint.pt` is the checkpoint used by the frozen test run. SHA-256 is recorded in `configs/Checkpoint_SHA256SUMS.txt`. Its development technical configuration is copied exactly to preserve its recorded configuration hash. It represents one completed training epoch, not a converged model or exact numerical reproduction of the original manuscript’s executed code.

## Result boundaries

- Frozen test: 53 windows / 5,088 intervals; departure satisfaction 46,035 / 229,683 = 20.0428%; assigned-session population. Frozen-test data has already been used only for the preserved final evaluation and is not available for further tuning.
- Corrected validation: Point 30B.4 is one validation day (2025-09-22), with 96/96 native AC convergence; departure satisfaction 1,941 / 4,617 = 42.0403%. It is a reconstructed deadline/peak/V2G inference policy, not the learned checkpoint’s matched validation score.
- Point 30B.5: candidate schedule was created, but changed-interval native AC verification did not complete; do not quote it as native-AC-verified performance.

Native AC convergence does not imply operational feasibility: voltage violations remained in the validation day. Fixed-Q screening and differentiable electrical surrogates are not equivalent to native AC power flow. Physical carbon and monetary fairness remain assumption/input dependent; do not convert dimensionless objective terms into physical units without verified scales.

## Known incomplete work

The battery calibration validation failed; DEG-3 coefficients, pack-scale NMC/graphite chemistry, temperature and degradation-cost parameters remain exploratory. Baselines/ablations are reconstructed and incomplete (A1 suspended); some policies produced equivalent dispatch after projection. S7/S8, matched individual terminal-energy fairness, full-year native AC validation, and multi-epoch convergence evidence remain unavailable. Original manuscript target values remain comparison references, not values to match artificially.
