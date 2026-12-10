# Figure Data (Figures 1–17)

Each `Figure_NN_Data.csv` is a normalized view of the existing Point 40 figure-wise numerical table. Numeric strings, units, manuscript values, and reproduced values are preserved. Columns distinguish original manuscript values from reproduced values and label each reproduced value as frozen-test, corrected-validation, reconstructed policy/sensitivity, training, configuration, conceptual, or unavailable where the saved records support that distinction. Experimental scope and source paths are recorded row by row.

Figures 1–2 are conceptual. `Figure_01_02_Configuration_Context.csv` points to relevant system configuration, architecture, and workflow rows from the 20 final tables; these settings are context, not figure performance measurements.

A status such as `Not comparable`, `Not reproduced`, or `Partially verified` is retained from the existing reconciliation and must not be read as successful reproduction. Frozen-test results and corrected validation results are explicitly distinguished.

See `Figure_Data_Index.csv` for row counts, sources, status classes, and SHA-256 checksums. No experiments were run to prepare these files.
