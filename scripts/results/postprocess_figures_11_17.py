"""Post-process existing PI-GNN-V2G scenario, comparison and training artifacts.

This script performs no model execution, fitting, tuning, training, or test-set
selection. Figures 15–17 are assessed for support and are not plotted where the
necessary sensitivity experiment inputs/results do not exist.
"""
from __future__ import annotations
import os

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path((os.environ.get("PIGNN_V2G_ROOT", Path(__file__).resolve().parents[2])))
OUT = ROOT / "33_Final_Result_Extraction"
FIG = OUT / "Figures_11_17"
EXP = ROOT / "30_Final_Experiments"
TRAIN = ROOT / "27_Temporal_Training"
VAL = ROOT / "28_Model_Validation"

plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 300, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})


def save_csv(df: pd.DataFrame, name: str) -> Path:
    p = OUT / name
    df.to_csv(p, index=False)
    return p


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    # Figure 11: reconstructed S1–S5 policies and the frozen proposed-model S6.
    scenario_status = pd.read_csv(EXP / "Point25_5_Operating_Scenario_Status.csv")
    baseline = pd.read_csv(EXP / "Point25_5_Baseline_Completed_Aggregates.csv")
    baseline = baseline.set_index("baseline")
    prior = json.loads((OUT / "Figures_03_10_Results_Summary.json").read_text(encoding="utf-8"))
    status_by_scenario = {str(r.scenario).split(" /")[0]: r for r in scenario_status.itertuples(index=False)}
    scenario_defs = [
        ("S1", "B1_UNCONTROLLED"), ("S2", "B2_G2V_TOU"), ("S3", "B3_RULE_V2G"),
        ("S4", "B4_E_P"), ("S5", "B5_CONTRACT_V2G"), ("S6", "FROZEN_PI_GNN")]
    srows = []
    for s, method in scenario_defs:
        if method == "FROZEN_PI_GNN":
            vals = {"windows": 53, "intervals": 5088,
                    "departures": prior["processed_assigned_departures"],
                    "departure_satisfaction_rate": prior["departure_satisfaction_rate_pct_all_assigned_departures"] / 100,
                    "grid_charge_kWh": prior["charging_grid_kWh"],
                    "grid_discharge_kWh": prior["discharging_grid_kWh"],
                    "unserved_arrivals": prior["unserved_arrivals_recorded_by_frozen_test_evaluator"],
                    "fixed_Q_transformer_overload_intervals": np.nan,
                    "runtime_seconds": float(pd.read_csv(EXP / "Frozen_Test_Window_Results.csv").runtime_seconds.sum())}
            run_status = "53/53: frozen proposed model test; mapped outputs reused"
        else:
            r = baseline.loc[method]
            vals = {"windows": int(r.windows), "intervals": int(r.intervals),
                    "departures": int(r.departures), "departure_satisfaction_rate": float(r.departure_satisfaction_rate),
                    "grid_charge_kWh": float(r.grid_charge_kWh), "grid_discharge_kWh": float(r.grid_discharge_kWh),
                    "unserved_arrivals": int(r.unserved_arrivals),
                    "fixed_Q_transformer_overload_intervals": int(r.fixed_Q_transformer_overload_intervals),
                    "runtime_seconds": float(r.runtime_seconds)}
            run_status = "53/53: reconstructed baseline policy; not original executed code"
        runtime_boundary = ("outer wall time for frozen 96-interval test worker including context preparation" if method == "FROZEN_PI_GNN" else "saved reconstructed policy-window runtime; not timing-equivalent to model inference")
        srows.append({"scenario": s, "method": method, **vals, "runtime_timing_boundary": runtime_boundary, "completion": run_status,
                      "economic_comparison": "WITHHELD: incomparable terminal energy and unverified cash ledger"})
    for s, meth, state, why in [
        ("S7", "renewable / uncertainty / grid-upgrade stress", "NOT_EXECUTED",
         "uncertainty amplitude 0.3 lacks a probability law and temporal process; configuration unapproved"),
        ("S8", "24,000-EV / home-charging scale", "NOT_EXECUTED",
         "no verified additional 4,000-EV session cohort or home infrastructure; budget entries conflict ($3,000 vs $2,500/$6,000 arms)")]:
        srows.append({"scenario": s, "method": meth, "windows": 0, "intervals": 0,
                      "departures": np.nan, "departure_satisfaction_rate": np.nan,
                      "grid_charge_kWh": np.nan, "grid_discharge_kWh": np.nan,
                      "unserved_arrivals": np.nan, "fixed_Q_transformer_overload_intervals": np.nan,
                      "runtime_seconds": np.nan, "runtime_timing_boundary": "not measured", "completion": state, "economic_comparison": why})
    scenario = pd.DataFrame(srows)
    save_csv(scenario, "Figure11_Scenario_Comparison.csv")
    fig, axs = plt.subplots(3, 1, figsize=(8.4, 8.1), sharex=True)
    done = scenario[scenario.scenario.isin([f"S{i}" for i in range(1, 7)])]
    x = np.arange(len(done)); labels = done.scenario.tolist()
    axs[0].bar(x, done.departure_satisfaction_rate * 100, color=["#52796F"] * 5 + ["#F4A261"])
    axs[0].set_ylabel("Departure satisfaction (%)"); axs[0].set_ylim(0, 50)
    axs[1].bar(x, done.grid_charge_kWh / 1000, color=["#52796F"] * 5 + ["#F4A261"])
    axs[1].set_ylabel("Grid charging (MWh)")
    axs[2].bar(x, done.grid_discharge_kWh, color=["#52796F"] * 5 + ["#F4A261"])
    axs[2].set_ylabel("Grid export (kWh)"); axs[2].set_xticks(x, labels)
    fig.suptitle("Figure 11. Available S1–S6 operating outcomes\nS1–S5 reconstructed policy runs; S6 frozen proposed model")
    fig.text(.99, .01, "S7–S8 not evaluated; see companion table for blockers. Cash comparisons withheld.", ha="right", fontsize=8)
    fig.tight_layout(rect=(0, .03, 1, .95)); fig.savefig(FIG / "Figure11_Scenario_Comparison.png"); plt.close(fig)

    # Figure 12: B1–B5, A6 actual aggregates plus all ablation status rows.
    model_vs = pd.read_csv(EXP / "Point25_5_Model_vs_Baselines.csv")
    a4 = json.loads((EXP / "Point25_6_A4_No_Incentive_Summary.json").read_text(encoding="utf-8"))
    agg = pd.read_csv(EXP / "Point25_5_Baseline_Completed_Aggregates.csv")
    comparisons = []
    for r in agg.itertuples(index=False):
        comparisons.append({"experiment": r.baseline, "type": "reconstructed policy baseline",
            "windows_completed": int(r.windows), "windows_total": 53,
            "departure_satisfaction_pct": float(r.departure_satisfaction_rate * 100),
            "departure_shortfalls": int(r.departure_shortfalls_gt_0p01),
            "grid_charge_kWh": float(r.grid_charge_kWh), "grid_discharge_kWh": float(r.grid_discharge_kWh),
            "unserved_arrivals": int(r.unserved_arrivals), "schedule_relationship": "A6/B1/B3 exact realized-schedule match; B2/B4/B5 shifted charge timing but same reported pooled service/energy",
            "result_status": "COMPLETE_RECONSTRUCTED_POLICY"})
    comparisons.append({"experiment": "S6_FROZEN_PI_GNN", "type": "frozen proposed model",
        "windows_completed": 53, "windows_total": 53,
        "departure_satisfaction_pct": prior["departure_satisfaction_rate_pct_all_assigned_departures"],
        "departure_shortfalls": int(prior["processed_assigned_departures"] - prior["satisfied_departures_0p01_SOC_tolerance"]),
        "grid_charge_kWh": prior["charging_grid_kWh"], "grid_discharge_kWh": prior["discharging_grid_kWh"],
        "unserved_arrivals": prior["unserved_arrivals_recorded_by_frozen_test_evaluator"],
        "schedule_relationship": "Reference frozen proposed-model outputs", "result_status": "COMPLETE_FROZEN_TEST"})
    comparisons.append({"experiment": "A4_ZERO_INCENTIVE", "type": "inference-only transfer intervention",
        "windows_completed": int(a4["windows"]), "windows_total": 53,
        "departure_satisfaction_pct": prior["departure_satisfaction_rate_pct_all_assigned_departures"],
        "departure_shortfalls": int(prior["processed_assigned_departures"] - prior["satisfied_departures_0p01_SOC_tolerance"]),
        "grid_charge_kWh": prior["charging_grid_kWh"], "grid_discharge_kWh": prior["discharging_grid_kWh"],
        "unserved_arrivals": prior["unserved_arrivals_recorded_by_frozen_test_evaluator"],
        "schedule_relationship": f"Dispatch unchanged; payment removed; transfer delta {a4['incremental_EV_cashflow_vs_frozen_USD']:.6f} USD",
        "result_status": "COMPLETE_INFERENCE_ONLY_NOT_RETRAINED"})
    # Recover suspended A1 progress and scientific boundary from the saved final report.
    report = (EXP / "Point25_6_Final_Report.md").read_text(encoding="utf-8", errors="replace")
    a1_windows = 11 if "11/53 windows" in report else 0
    for name, typ, n, status, rel in [
        ("A1_NO_PROJECTION", "inference-only counterfactual", a1_windows, "SUSPENDED_INCOMPLETE", "unprojected requests are not feasible dispatch"),
        ("A2_NO_PHYSICS_LOSS", "retrained ablation", 0, "NOT_RUN_RETRAINED_REQUIRED", "requires matched retraining/validation"),
        ("A3_NO_GRAPH", "retrained architecture ablation", 0, "NOT_RUN_ARCHITECTURE_RECONSTRUCTION_REQUIRED", "parameter-matched no-graph architecture is not uniquely specified"),
        ("A5_DEGRADATION_DISABLED", "inference-only sensitivity", 0, "NOT_RUN", "no complete paired sensitivity outputs"),
        ("B6_MLP", "baseline comparator", 0, "BLOCKED_SOURCE_SPECIFICATION", "architecture/targets/training recipe absent"),
        ("B7_LSTM", "baseline comparator", 0, "BLOCKED_SOURCE_SPECIFICATION", "architecture/targets/training recipe absent"),
        ("B8_STANDARD_GNN", "baseline comparator", 0, "BLOCKED_SOURCE_SPECIFICATION", "convolution/relation/training recipe absent")]:
        comparisons.append({"experiment": name, "type": typ, "windows_completed": n, "windows_total": 53,
            "departure_satisfaction_pct": np.nan, "departure_shortfalls": np.nan, "grid_charge_kWh": np.nan,
            "grid_discharge_kWh": np.nan, "unserved_arrivals": np.nan,
            "schedule_relationship": rel, "result_status": status})
    cdf = pd.DataFrame(comparisons)
    save_csv(cdf, "Figure12_Baseline_Ablation_Comparison.csv")
    diffs = pd.read_csv(EXP / "Point25_6_All_Window_Schedule_Difference_Summary.csv")
    diffs.to_csv(OUT / "Figure12_Policy_Schedule_Difference_Evidence.csv", index=False)
    completed = cdf[cdf.result_status.str.startswith("COMPLETE") & cdf.departure_satisfaction_pct.notna()]
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 4.1))
    axs[0].bar(completed.experiment, completed.departure_satisfaction_pct, color="#52796F")
    axs[0].set_ylabel("Departure satisfaction (%)"); axs[0].tick_params(axis="x", rotation=55)
    axs[1].bar(completed.experiment, completed.grid_charge_kWh / 1e6, label="Charging", color="#277DA1")
    axs[1].bar(completed.experiment, completed.grid_discharge_kWh / 1e6, label="Discharging", color="#F3722C")
    axs[1].set_ylabel("Grid energy (GWh)"); axs[1].tick_params(axis="x", rotation=55); axs[1].legend(frameon=False)
    fig.suptitle("Figure 12. Completed baseline and inference-only comparisons\nA2/A3/A5 retrained variants and B6–B8 were not run")
    fig.tight_layout(); fig.savefig(FIG / "Figure12_Baseline_Ablation_Comparison.png"); plt.close(fig)

    # Figure 13: runtime and memory from actual stage records. Timing boundaries
    # are preserved as separate categories rather than pooled together.
    train_manifest = pd.read_csv(TRAIN / "Training_Window_Execution_Manifest.csv")
    train_manifest["complete_window"] = train_manifest.complete_window.astype(str).str.lower().eq("true")
    tw = train_manifest[(train_manifest.complete_window) & (train_manifest.interval_count == 96)].copy()
    if len(tw) != 246 or tw.date_utc.nunique() != 246:
        raise RuntimeError(f"Full training epoch manifest not 246 unique windows: {len(tw)}")
    val = pd.read_csv(VAL / "Validation_Window_Results.csv")
    test = pd.read_csv(EXP / "Frozen_Test_Window_Results.csv")
    rows = []
    for stage, d, boundary in [
        ("training", tw, "96-interval training loop reported by trainer after context preparation; context/reference setup time excluded"),
        ("validation", val, "one 96-interval worker wall time around run_slice; includes window-context preparation and evaluation"),
        ("frozen_test", test, "one 96-interval worker wall time around run_slice; includes test-context preparation and evaluation")]:
        for r in d.itertuples(index=False):
            rows.append({"stage": stage, "window_id": getattr(r, "window_id", getattr(r, "date_utc", "")),
                "intervals": int(getattr(r, "interval_count", getattr(r, "intervals", 96))),
                "runtime_seconds": float(r.runtime_seconds),
                "peak_process_RSS_GiB": float(r.peak_process_rss_gib),
                "peak_GPU_allocated_GiB": float(r.gpu_peak_allocated_gib),
                "timing_boundary": boundary})
    runtime = pd.DataFrame(rows)
    save_csv(runtime, "Figure13_Runtime_Memory_Window_Records.csv")
    runtime_summary = runtime.groupby("stage", as_index=False).agg(
        windows=("window_id", "nunique"), intervals=("intervals", "sum"),
        runtime_mean_s=("runtime_seconds", "mean"), runtime_median_s=("runtime_seconds", "median"),
        runtime_p95_s=("runtime_seconds", lambda x: float(x.quantile(.95))), runtime_total_s=("runtime_seconds", "sum"),
        peak_RSS_mean_GiB=("peak_process_RSS_GiB", "mean"), peak_RSS_max_GiB=("peak_process_RSS_GiB", "max"),
        peak_GPU_mean_GiB=("peak_GPU_allocated_GiB", "mean"), peak_GPU_max_GiB=("peak_GPU_allocated_GiB", "max"))
    runtime_summary["timing_boundary"] = [runtime[runtime.stage.eq(s)].timing_boundary.iloc[0] for s in runtime_summary.stage]
    save_csv(runtime_summary, "Figure13_Runtime_Memory_Summary.csv")
    fig, axs = plt.subplots(1, 3, figsize=(9.4, 4.1))
    order = ["training", "validation", "frozen_test"]
    names = ["Train loop*", "Validation†", "Frozen test†"]
    arrays = [runtime.loc[runtime.stage.eq(s), "runtime_seconds"].to_numpy() for s in order]
    axs[0].boxplot(arrays, tick_labels=names, showfliers=False); axs[0].set_ylabel("Seconds per 96-interval window")
    for ax, col, label in [(axs[1], "peak_process_RSS_GiB", "Peak process RSS (GiB)"),
                           (axs[2], "peak_GPU_allocated_GiB", "Peak GPU allocation (GiB)")]:
        arrays = [runtime.loc[runtime.stage.eq(s), col].to_numpy() for s in order]
        ax.boxplot(arrays, tick_labels=names, showfliers=False); ax.set_ylabel(label)
    fig.suptitle("Figure 13. Measured runtime and memory by execution stage")
    fig.text(.01, .01, "*Training loop timer excludes context/reference preparation. †Validation/test worker timer includes context preparation. No extrapolation beyond these observed windows.", fontsize=7.5)
    fig.tight_layout(rect=(0, .07, 1, .94)); fig.savefig(FIG / "Figure13_Runtime_Memory_Scalability.png"); plt.close(fig)

    # Figure 14: actual per-window training and validation objectives, not an
    # epoch-convergence curve. Exactly one epoch was completed.
    loss = pd.read_csv(TRAIN / "Training_Loss_History.csv")
    complete = loss.training_window_complete.astype(str).str.lower().eq("true")
    train_loss = loss[complete & loss.partition.eq("train")].copy()
    train_loss["total_loss"] = pd.to_numeric(train_loss.total_loss, errors="coerce")
    train_windows = train_loss.groupby("window_date", as_index=False).agg(
        intervals=("interval_index", "count"), train_objective_mean=("total_loss", "mean"),
        train_objective_std=("total_loss", "std"))
    train_windows["date_utc"] = train_windows.window_date
    if len(train_windows) != 246 or not train_windows.intervals.eq(96).all():
        raise RuntimeError(f"Training loss extraction expected 246x96, found {len(train_windows)}")
    val_windows = val[["date_utc", "intervals", "total_normalized_objective_mean"]].copy()
    val_windows = val_windows.rename(columns={"total_normalized_objective_mean": "validation_objective_mean"})
    train_windows.to_csv(OUT / "Figure14_Training_Per_Window_Objectives.csv", index=False)
    val_windows.to_csv(OUT / "Figure14_Validation_Per_Window_Objectives.csv", index=False)
    perf_summary = pd.DataFrame([
        {"partition": "train", "windows": len(train_windows), "intervals": int(train_windows.intervals.sum()),
         "mean_window_objective": float(train_windows.train_objective_mean.mean()), "std_window_objective": float(train_windows.train_objective_mean.std()),
         "min_window_objective": float(train_windows.train_objective_mean.min()), "max_window_objective": float(train_windows.train_objective_mean.max()),
         "protocol": "one completed epoch; interval-level recurrent updates; not a convergence study"},
        {"partition": "validation", "windows": len(val_windows), "intervals": int(val_windows.intervals.sum()),
         "mean_window_objective": float(val_windows.validation_objective_mean.mean()), "std_window_objective": float(val_windows.validation_objective_mean.std()),
         "min_window_objective": float(val_windows.validation_objective_mean.min()), "max_window_objective": float(val_windows.validation_objective_mean.max()),
         "protocol": "44 frozen validation windows after the single epoch; no optimizer updates"}])
    save_csv(perf_summary, "Figure14_Training_Validation_Objective_Summary.csv")
    fig, axs = plt.subplots(2, 1, figsize=(8.6, 6.3))
    tx = pd.to_datetime(train_windows.date_utc)
    axs[0].plot(tx, train_windows.train_objective_mean, lw=.8, color="#277DA1")
    axs[0].set(title="Training partition: per-window mean objective (one epoch)", ylabel="Objective (normalized as saved)")
    vx = pd.to_datetime(val_windows.date_utc)
    axs[1].plot(vx, val_windows.validation_objective_mean, marker="o", ms=2.5, lw=.8, color="#F3722C")
    axs[1].set(title="Validation partition: frozen-model per-window objective", ylabel="Objective (normalized as saved)", xlabel="Window date")
    fig.suptitle("Figure 14. Training and validation performance; one epoch, no convergence claim")
    fig.tight_layout(); fig.savefig(FIG / "Figure14_Training_Validation_Performance.png"); plt.close(fig)

    # Figures 15–17 support assessment. No numeric sensitivity curve is
    # generated when the experimental arms or inputs were never executed.
    sensitivity = pd.DataFrame([
        {"figure": "Figure 15", "sensitivity": "Forecast/renewable uncertainty", "existing_data": "S7 proposal records renewable multiplier 1.25 and uncertainty amplitude 0.3; no forecast-error samples, probability law, correlation process, or completed S7 windows.", "saved_outcomes": "0/53 S7 windows", "status": "UNSUPPORTED_FOR_NUMERIC_FIGURE", "exact_missing_inputs": "researcher-approved uncertainty distribution and temporal process; paired scenario predictions/results"},
        {"figure": "Figure 16", "sensitivity": "EV adoption", "existing_data": "Existing registered fleet/session cohort is 20,000 EVs; S8 proposes 24,000 but has no verified 4,000 additional EV sessions or matching home-charging infrastructure.", "saved_outcomes": "0/53 S8 windows", "status": "UNSUPPORTED_FOR_NUMERIC_FIGURE", "exact_missing_inputs": "verified additional EV/session cohort, infrastructure assignment, and approved population scaling protocol"},
        {"figure": "Figure 17", "sensitivity": "Grid upgrade", "existing_data": "Native network and a 15-port infrastructure alternative are documented; no set of upgraded native transformer/feeder ratings and no evaluated upgrade cases are saved.", "saved_outcomes": "0 completed upgrade scenarios", "status": "UNSUPPORTED_FOR_NUMERIC_FIGURE", "exact_missing_inputs": "defined equipment upgrades, capital/economic boundary, recalculated operating profiles, and executed matched upgrade cases"},
    ])
    save_csv(sensitivity, "Figures15_17_Sensitivity_Support.csv")

    # Update only Figure 11–17 rows in the existing coverage matrix.
    matrix_path = OUT / "Manuscript_Final_Completion_Matrix.csv"
    matrix = pd.read_csv(matrix_path)
    updates = {
        "Figure 11": {
            "actual_extracted_performance_values": "S1–S5 reconstructed policy baselines and S6 frozen proposed model have actual 53-window/5,088-interval outcomes. S1–S5 each: 41.5094% departure satisfaction, 4,050,627.769 kWh charge, 0 kWh export, 35,704 unserved arrivals. S6: 20.04284%, 1,949,192.671 kWh charge, 8.289 kWh export, 35,704 unserved arrivals. S7/S8 0 windows.",
            "numerical_difference": "S6 vs S1–S5: -21.4665 percentage points departure satisfaction; -2,101,435.098 kWh charging; +8.289 kWh export; unserved arrivals unchanged. Economic comparison withheld.",
            "supporting_data_files": "Figure11_Scenario_Comparison.csv; Figures_03_10_Results_Summary.json; Point25_5_Baseline_Completed_Aggregates.csv; Point25_5_Operating_Scenario_Status.csv; Figures_11_17/Figure11_Scenario_Comparison.png",
            "status": "partially supported",
            "minimum_action_required": "Label S1–S5 as reconstructed comparators and S6 as frozen model; S7/S8 require approved inputs and execution or removal of those result claims; do not claim cash superiority."},
        "Figure 12": {
            "actual_extracted_performance_values": "B1/B3/A6 have identical realized schedules in saved paired audit; B2/B4/B5 shift charge timing but have identical pooled service and energy outcomes. A4 completed 53-window inference-only payment removal with unchanged dispatch. A1 suspended at 11/53; A2/A3/A5 retrained ablations not run; B6–B8 blocked by missing source training specifications.",
            "numerical_difference": "Complete B1–B5/A6: 41.5094% departure satisfaction and 4,050,627.769 kWh charge; proposed S6: 20.04284% and 1,949,192.671 kWh. A4 removes $0.780793 transfer only; dispatch is unchanged. No full ablation effect estimate.",
            "supporting_data_files": "Figure12_Baseline_Ablation_Comparison.csv; Figure12_Policy_Schedule_Difference_Evidence.csv; Point25_6_A4_No_Incentive_Summary.json; Point25_6_Comparator_Ablation_Resolution.csv; Figures_11_17/Figure12_Baseline_Ablation_Comparison.png",
            "status": "partially supported",
            "minimum_action_required": "Report exact-schedule equivalence separately from equal pooled outcomes; run source-defined retrained ablations or remove unsupported causal ablation claims."},
        "Figure 13": {
            "actual_extracted_performance_values": "Measured 96-interval workers: training 246 windows, validation 44, test 53. Validation mean 286.78 s/window (end-to-end including context); test mean 430.88 s/window (end-to-end including context). Training loop-only timings and process/GPU memory distributions are in the supporting table; timing boundaries are separate.",
            "numerical_difference": "Not comparable to manuscript per-decision latency because the saved measurements are complete 96-interval worker timings on the current host, with differing context timing boundaries.",
            "supporting_data_files": "Figure13_Runtime_Memory_Window_Records.csv; Figure13_Runtime_Memory_Summary.csv; Training_Window_Execution_Manifest.csv; Validation_Window_Results.csv; Frozen_Test_Window_Results.csv; Figures_11_17/Figure13_Runtime_Memory_Scalability.png",
            "status": "partially supported",
            "minimum_action_required": "Keep exact timing boundaries and current hardware explicit; withdraw or separately re-benchmark original per-decision latency and 20,000-active-EV claims."},
        "Figure 14": {
            "actual_extracted_performance_values": "One complete training epoch: 246 windows/23,616 intervals. Validation: 44 windows/4,224 intervals. Per-window means and distributions generated from saved objective logs. This is one epoch plus one validation pass; it is not a convergence history.",
            "numerical_difference": "The original convergence and claimed feasibility curves cannot be numerically compared; existing logs contain one epoch only and the saved objective is not equivalent to every reported original metric.",
            "supporting_data_files": "Figure14_Training_Per_Window_Objectives.csv; Figure14_Validation_Per_Window_Objectives.csv; Figure14_Training_Validation_Objective_Summary.csv; Training_Loss_History.csv; Validation_Window_Results.csv; Figures_11_17/Figure14_Training_Validation_Performance.png",
            "status": "partially supported",
            "minimum_action_required": "Present per-window one-epoch performance only; remove convergence claims and do not infer convergence from the single epoch."},
        "Figure 15": {
            "actual_extracted_performance_values": "No uncertainty experiment is supported by saved outputs; S7 is 0/53 windows and uncertainty amplitude 0.3 has no defined probability law or temporal correlation process.",
            "numerical_difference": "Unavailable; no uncertainty curves or performance values calculated.",
            "supporting_data_files": "Figures15_17_Sensitivity_Support.csv; Point25_6_S7_S8_Input_Resolution.csv; Point25_5_Operating_Scenario_Status.csv",
            "status": "unsupported",
            "minimum_action_required": "Define and approve uncertainty process and paired scenario protocol, or remove Figure 15 numerical claims."},
        "Figure 16": {
            "actual_extracted_performance_values": "No adoption sweep is supported; 20,000-EV source population exists, but proposed 24,000-EV S8 has no verified extra 4,000-EV sessions/infrastructure and 0/53 windows.",
            "numerical_difference": "Unavailable; no adoption outcomes calculated.",
            "supporting_data_files": "Figures15_17_Sensitivity_Support.csv; Point25_6_S7_S8_Input_Resolution.csv; Point25_5_Operating_Scenario_Status.csv",
            "status": "unsupported",
            "minimum_action_required": "Obtain a justified additional cohort and infrastructure mapping with approved scaling protocol, or remove Figure 16 claims."},
        "Figure 17": {
            "actual_extracted_performance_values": "No grid-upgrade outcome sweep exists. Native network data and a 15-port infrastructure alternative do not constitute executed transformer/feeder upgrade cases.",
            "numerical_difference": "Unavailable; no upgrade outcomes calculated.",
            "supporting_data_files": "Figures15_17_Sensitivity_Support.csv; 18A_Power_Flow_and_Fleet_Capacity_Validation/Native_Pandapower_Network.json; 24A_Configuration_Lock_and_Software_Readiness/Scientific_Production_Candidate_Configuration.json; 24A_Configuration_Lock_and_Software_Readiness/Final_Technical_Decision_Register.csv",
            "status": "unsupported",
            "minimum_action_required": "Define equipment upgrades and economic boundary and execute matched network cases, or remove Figure 17 quantitative claims."},
    }
    for item, vals in updates.items():
        ix = matrix.original_item.eq(item)
        if not ix.any():
            raise RuntimeError(f"Coverage matrix row missing: {item}")
        for col, value in vals.items():
            matrix.loc[ix, col] = value
    matrix.to_csv(matrix_path, index=False)

    # One compact reproducibility manifest covering this stage and the revised matrix.
    manifest = OUT / "Figures_11_17_SHA256SUMS.txt"
    artifacts = [matrix_path] + [p for p in OUT.glob("Figure11_*.csv")] + [p for p in OUT.glob("Figure12_*.csv")]
    artifacts += [OUT / "Figure13_Runtime_Memory_Window_Records.csv", OUT / "Figure13_Runtime_Memory_Summary.csv",
                  OUT / "Figure14_Training_Per_Window_Objectives.csv", OUT / "Figure14_Validation_Per_Window_Objectives.csv",
                  OUT / "Figure14_Training_Validation_Objective_Summary.csv", OUT / "Figures15_17_Sensitivity_Support.csv",
                  OUT / "postprocess_figures_11_17.py"]
    artifacts += list(FIG.glob("*.png"))
    lines = []
    for p in sorted(set(artifacts)):
        if p.exists(): lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()} *{p.relative_to(OUT).as_posix()}")
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for line in lines:
        digest, rel = line.split(" *", 1)
        if hashlib.sha256((OUT / rel).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"SHA256 self-check failed: {rel}")

    print(json.dumps({"scenario_rows": len(scenario), "baseline_ablation_rows": len(cdf),
        "completed_training_windows": len(tw), "validation_windows": len(val), "test_windows": len(test),
        "training_intervals": int(tw.interval_count.sum()), "validation_intervals": int(val.intervals.sum()),
        "test_intervals": int(test.intervals.sum()), "figure_files": [p.name for p in sorted(FIG.glob("*.png"))],
        "sensitivity_results": "Figures 15–17 unsupported by saved executed experiment outputs; no numeric curves generated",
        "sha256_entries_verified": len(lines), "coverage_matrix": str(matrix_path)}, indent=2))


if __name__ == "__main__":
    main()
