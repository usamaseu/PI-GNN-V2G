"""Rebuild manuscript Figures 3–10 from the frozen test artifacts only.

No model, checkpoint, raw dataset, or test partition is modified.  The script
streams the saved Parquet dispatch ledger and reads one-day caches at a time.
The SimBench date mapping matches the already-used representative AC workflow
(same month/day in 2016, 15-minute intervals); results using it are labeled as
mapped model inputs, not observed 2025 measurements.
"""
from __future__ import annotations
import os

import glob
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path((os.environ.get("PIGNN_V2G_ROOT", Path(__file__).resolve().parents[2])))
OUT = ROOT / "33_Final_Result_Extraction"
FIG = OUT / "Figures_03_10"
EXPERIMENTS = ROOT / "30_Final_Experiments"
RUN = EXPERIMENTS / "Test_Evaluation"
CACHE = ROOT / "27_Temporal_Training" / "Frozen_Test_Window_Session_Cache"
ND = ROOT / "18_Connected_Electrical_Network"
SIM = ROOT / "17_Data_Preprocessing_and_Synchronization" / "Processed_SimBench_Scenario0"
PARQUET = EXPERIMENTS / "Final_Test_Dispatch_Energy_Ledger.parquet"

plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 300, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})


def one(pattern: str, label: str) -> Path:
    found = glob.glob(pattern)
    if len(found) != 1:
        raise RuntimeError(f"Expected exactly one {label}; found {len(found)}: {pattern}")
    return Path(found[0])


def simbench_inputs(dates: list[str]) -> pd.DataFrame:
    """Return base P and prescribed RES profile for test times via documented map."""
    loads = pd.read_csv(ND / "Selected_Network_Loads.csv")
    gens = pd.read_csv(ND / "Selected_Network_Generators.csv")
    lp = pd.read_csv(SIM / "LoadProfile.csv", sep=";")
    rp = pd.read_csv(SIM / "RESProfile.csv", sep=";")
    lp["dt"] = pd.to_datetime(lp["time"], format="%d.%m.%Y %H:%M")
    rp["dt"] = pd.to_datetime(rp["time"], format="%d.%m.%Y %H:%M")
    lp = lp.set_index("dt")
    rp = rp.set_index("dt")
    timestamps = []
    for day in dates:
        day_ts = pd.Timestamp(day)
        for k in range(96):
            timestamps.append((day, k, pd.Timestamp(2016, day_ts.month, day_ts.day)
                               + pd.Timedelta(minutes=15 * k)))
    tdf = pd.DataFrame(timestamps, columns=["date_utc", "interval_index", "simbench_profile_timestamp"])
    ts = pd.DatetimeIndex(tdf.simbench_profile_timestamp)
    if not ts.isin(lp.index).all() or not ts.isin(rp.index).all():
        missing = ts[~ts.isin(lp.index) | ~ts.isin(rp.index)][:5].tolist()
        raise RuntimeError(f"Existing SimBench mapped profiles lack timestamps: {missing}")
    lrows, rrows = lp.loc[ts], rp.loc[ts]
    # Match the native AC implementation: sum all selected load/generator
    # records sharing a profile, after multiplying profile values by P_MW.
    base = np.zeros(len(tdf), dtype=np.float64)
    for profile, group in loads.groupby("profile", sort=False):
        col = f"{profile}_pload"
        if col not in lrows:
            raise KeyError(f"No native load profile column {col}")
        base += float(group.pLoad_MW.sum()) * pd.to_numeric(lrows[col]).to_numpy()
    res = np.zeros(len(tdf), dtype=np.float64)
    for profile, group in gens.groupby("profile", sort=False):
        if profile not in rrows:
            raise KeyError(f"No native RES profile column {profile}")
        res += float(group.pRES.sum()) * pd.to_numeric(rrows[profile]).to_numpy()
    tdf["nonEV_demand_MW_mapped"] = base
    tdf["renewable_injection_MW_mapped"] = res
    tdf["calendar_mapping"] = "SimBench 2016 same month/day; 15-min; provisional mapping"
    return tdf


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    windows = pd.read_csv(EXPERIMENTS / "Frozen_Test_Window_Results.csv")
    windows = windows[(windows.partition == "test") & (windows.status == "PASS")].copy()
    windows["date_utc"] = pd.to_datetime(windows.date_utc).dt.strftime("%Y-%m-%d")
    dates = sorted(windows.date_utc.unique().tolist())
    if len(dates) != 53 or windows.intervals.sum() != 5088:
        raise RuntimeError(f"Frozen test manifest mismatch: {len(dates)} windows, {windows.intervals.sum()} intervals")

    # Collect only 53*96 interval aggregates; never materialize the full ledger.
    interval_parts: list[pd.DataFrame] = []
    soc_latest: dict[str, tuple[int, float]] = {}
    pf = pq.ParquetFile(PARQUET)
    required = ["date_utc", "interval_index", "session_id", "exact_overlap_hours",
                "charge_kw", "discharge_kw", "candidate_grid_charge_kWh",
                "candidate_grid_discharge_kWh", "realized_SOC_after"]
    ledger_rows = 0
    seen_keys = set()
    max_charge_energy_formula_residual = 0.0
    max_discharge_energy_formula_residual = 0.0
    # Session-interval uniqueness and aggregation are checked batchwise.
    for batch in pf.iter_batches(batch_size=250_000, columns=required):
        d = batch.to_pandas()
        ledger_rows += len(d)
        d["date_utc"] = pd.to_datetime(d.date_utc).dt.strftime("%Y-%m-%d")
        d = d[d.date_utc.isin(dates)]
        if d.empty:
            continue
        keydup = d.duplicated(["date_utc", "session_id", "interval_index"]).sum()
        if keydup:
            raise RuntimeError(f"Duplicate session/interval keys in a streamed ledger batch: {keydup}")
        d["interval_index"] = d.interval_index.astype(int)
        d["exact_overlap_hours"] = pd.to_numeric(d.exact_overlap_hours, errors="coerce").fillna(0.)
        for col in ["charge_kw", "discharge_kw"]:
            d[col] = pd.to_numeric(d[col], errors="coerce").fillna(0.)
        d["candidate_grid_charge_kWh"] = pd.to_numeric(d.candidate_grid_charge_kWh, errors="coerce").fillna(0.)
        d["candidate_grid_discharge_kWh"] = pd.to_numeric(d.candidate_grid_discharge_kWh, errors="coerce").fillna(0.)
        if len(d):
            max_charge_energy_formula_residual = max(max_charge_energy_formula_residual, float((d.candidate_grid_charge_kWh - d.charge_kw * d.exact_overlap_hours).abs().max()))
            max_discharge_energy_formula_residual = max(max_discharge_energy_formula_residual, float((d.candidate_grid_discharge_kWh - d.discharge_kw * d.exact_overlap_hours).abs().max()))
        d["realized_SOC_after"] = pd.to_numeric(d.realized_SOC_after, errors="coerce")
        g = d.groupby(["date_utc", "interval_index"], as_index=False).agg(
            connected_session_interval_records=("session_id", "size"),
            exact_overlap_hours_sum=("exact_overlap_hours", "sum"),
            charge_grid_kWh=("candidate_grid_charge_kWh", "sum"),
            discharge_grid_kWh=("candidate_grid_discharge_kWh", "sum"),
            soc_overlap_weighted_sum=("realized_SOC_after", lambda x: float(np.nansum(x.to_numpy() * d.loc[x.index, "exact_overlap_hours"].to_numpy()))),
            soc_valid_overlap_hours=("realized_SOC_after", lambda x: float(np.nansum(d.loc[x.index, "exact_overlap_hours"].to_numpy()[x.notna().to_numpy()]))),
        )
        interval_parts.append(g)
        # Preserve the last realized state for each session to match departures.
        d = d[(d.exact_overlap_hours > 0) & d.realized_SOC_after.notna()]
        if not d.empty:
            d["order"] = pd.to_datetime(d.date_utc, utc=True).astype("int64") + d.interval_index * 900_000_000_000
            last = d.sort_values("order").drop_duplicates("session_id", keep="last")[["session_id", "order", "realized_SOC_after"]]
            for r in last.itertuples(index=False, name=None):
                sid, order, soc = str(r[0]), int(r[1]), float(r[2])
                if sid not in soc_latest or order > soc_latest[sid][0]:
                    soc_latest[sid] = (order, soc)

    if not interval_parts:
        raise RuntimeError("No test dispatch ledger rows found")
    interval = pd.concat(interval_parts, ignore_index=True)
    # Different Parquet batches may contain a key split; aggregate again before
    # asserting exactly one row per frozen window interval.
    interval = interval.groupby(["date_utc", "interval_index"], as_index=False).agg(
        connected_session_interval_records=("connected_session_interval_records", "sum"),
        exact_overlap_hours_sum=("exact_overlap_hours_sum", "sum"),
        charge_grid_kWh=("charge_grid_kWh", "sum"),
        discharge_grid_kWh=("discharge_grid_kWh", "sum"),
        soc_overlap_weighted_sum=("soc_overlap_weighted_sum", "sum"),
        soc_valid_overlap_hours=("soc_valid_overlap_hours", "sum"))
    expected = pd.MultiIndex.from_product([dates, range(96)], names=["date_utc", "interval_index"])
    actual = pd.MultiIndex.from_frame(interval[["date_utc", "interval_index"]])
    missing_intervals = expected.difference(actual)
    if len(interval) != 5088 or len(missing_intervals):
        raise RuntimeError(f"Dispatch interval coverage mismatch: rows={len(interval)}, missing={len(missing_intervals)}")
    interval["charge_grid_avg_kW"] = interval.charge_grid_kWh / .25
    interval["discharge_grid_avg_kW"] = interval.discharge_grid_kWh / .25
    interval["net_EV_avg_kW"] = interval.charge_grid_avg_kW - interval.discharge_grid_avg_kW
    interval["soc_overlap_weighted_mean"] = interval.soc_overlap_weighted_sum / interval.soc_valid_overlap_hours.replace(0, np.nan)

    # Exact satisfaction denominator: unique assigned test sessions whose
    # departure timestamp falls inside the frozen test date set.
    departures = []
    cache_rows = 0
    test_cache_ids: set[str] = set()
    assigned_test_ids: set[str] = set()
    unassigned_test_ids: set[str] = set()
    for day in dates:
        cp = CACHE / f"date={day}.csv.gz"
        c = pd.read_csv(cp, compression="gzip", usecols=["session_id", "departure_utc", "departure_SOC_target_assumption", "assigned", "target_data_split"])
        cache_rows += len(c)
        is_test = c.target_data_split.eq("test")
        assigned_mask = c.assigned.astype(str).str.lower().isin(["true", "1"])
        test_cache_ids.update(c.loc[is_test, "session_id"].astype(str))
        assigned_test_ids.update(c.loc[is_test & assigned_mask, "session_id"].astype(str))
        unassigned_test_ids.update(c.loc[is_test & ~assigned_mask, "session_id"].astype(str))
        c = c[is_test & assigned_mask].copy()
        c["departure_utc"] = pd.to_datetime(c.departure_utc, utc=True, errors="coerce")
        c = c[c.departure_utc.dt.strftime("%Y-%m-%d").isin(dates)]
        departures.append(c)
    dep = pd.concat(departures, ignore_index=True).drop_duplicates("session_id", keep="last")
    dep["realized_SOC_at_departure"] = dep.session_id.astype(str).map({k: v[1] for k, v in soc_latest.items()})
    dep["target_SOC"] = pd.to_numeric(dep.departure_SOC_target_assumption, errors="coerce")
    dep["soc_shortfall"] = dep.target_SOC - dep.realized_SOC_at_departure
    dep["state_record_available"] = dep.realized_SOC_at_departure.notna()
    dep["satisfied_with_0p01_SOC_tolerance"] = dep.state_record_available & (dep.soc_shortfall <= .01)
    dep.to_csv(OUT / "Figure06_Departure_SOC_Records.csv", index=False)
    denominator_audit = pd.DataFrame([
        ["unique test-split sessions represented in daily caches", len(test_cache_ids), "unique session_id across 53 daily cache files"],
        ["unique assigned test-split sessions represented in caches", len(assigned_test_ids), "assigned=true and target_data_split=test"],
        ["unique unassigned test-split sessions represented in caches", len(unassigned_test_ids), "assigned=false; retained outside departure satisfaction denominator"],
        ["assigned test-split sessions with no departure inside frozen test dates", len(assigned_test_ids - set(dep.session_id.astype(str))), "not included in departure denominator; departure may fall outside horizon"],
        ["assigned sessions departing inside the 53 frozen test dates", int(dep.session_id.nunique()), "satisfaction denominator; deduplicated by session_id"],
        ["assigned departures with a saved realized SOC state", int(dep.state_record_available.sum()), "matched against latest saved realized_SOC_after"],
        ["assigned departures meeting target within 0.01 SOC", int(dep.satisfied_with_0p01_SOC_tolerance.sum()), "target SOC from matching frozen session cache"],
        ["unserved arrivals recorded by frozen test evaluator", int(windows.unserved_arrivals.sum()), "arrival-side count; not included as a successful departure"],
    ], columns=["population_or_measure", "count", "definition"])
    denominator_audit.to_csv(OUT / "Figure06_Population_Denominator_Audit.csv", index=False)
    dep["departure_date_utc"] = dep.departure_utc.dt.strftime("%Y-%m-%d")
    dep_summary = dep.groupby("departure_date_utc", as_index=False).agg(
        departures=("session_id", "nunique"), state_records_available=("state_record_available", "sum"),
        satisfied=("satisfied_with_0p01_SOC_tolerance", "sum"),
        missing_state_records=("state_record_available", lambda x: int((~x).sum())),
        mean_shortfall_SOC=("soc_shortfall", "mean"), max_shortfall_SOC=("soc_shortfall", "max"))
    dep_summary = dep_summary.rename(columns={"departure_date_utc": "date_utc"})
    dep_summary["departure_satisfaction_rate_pct"] = dep_summary.satisfied / dep_summary.departures * 100
    dep_summary.to_csv(OUT / "Figure06_Departure_SOC_Daily_Summary.csv", index=False)

    # Interval physical profiles from the already verified SimBench mapping.
    phys = simbench_inputs(dates)
    interval = interval.merge(phys, on=["date_utc", "interval_index"], validate="one_to_one")
    interval["system_load_with_EV_MW_mapped"] = interval.nonEV_demand_MW_mapped + interval.net_EV_avg_kW / 1000
    interval["system_load_charge_only_counterfactual_MW_mapped"] = interval.nonEV_demand_MW_mapped + interval.charge_grid_avg_kW / 1000
    interval["peak_reduction_due_to_realized_discharge_MW"] = np.nan
    interval.to_csv(OUT / "Figures_03_10_Interval_Profiles.csv", index=False)

    # Existing logged residual and the nine raw objective terms. Their CSV
    # schema gives no physical units, so retain the exact logged values.
    component = pd.read_csv(EXPERIMENTS / "Frozen_Test_Objective_Components.csv")
    component = component[component.window_id.isin([f"UTC_{d}" for d in dates])].copy()
    component["date_utc"] = component.window_id.str.replace("UTC_", "", regex=False)
    component.to_csv(OUT / "Figures_03_10_Objective_Component_Values.csv", index=False)
    balance_parts, incentive_parts = [], []
    for day in dates:
        hist = one(str(RUN / f"Objective_History_{day.replace('-', '')}_i0_n96_*.csv"), f"objective history {day}")
        h = pd.read_csv(hist, usecols=["interval_index", "power_balance_residual"])
        h["date_utc"] = day
        balance_parts.append(h)
        ex = one(str(RUN / f"Interval_Execution_{day.replace('-', '')}_i0_n96_*.csv"), f"interval execution {day}")
        x = pd.read_csv(ex, usecols=["interval_index", "raw_incentive_logit_mean", "realized_budget_remaining_usd"])
        x["date_utc"] = day
        incentive_parts.append(x)
    balance = pd.concat(balance_parts, ignore_index=True)
    incentive = pd.concat(incentive_parts, ignore_index=True)
    if len(balance) != 5088 or balance.duplicated(["date_utc", "interval_index"]).any():
        raise RuntimeError("Objective residual interval records are incomplete or duplicated")

    # Realized incentive payments are saved in projected-state CSVs, separate
    # from the compact Parquet ledger. Aggregate one file/day.
    pay_parts = []
    for day in dates:
        p = one(str(RUN / f"Realized_Projected_State_{day.replace('-', '')}_i0_n96_*.csv"), f"realized projection {day}")
        x = pd.read_csv(p, usecols=["interval_index", "realized_incentive_payment_usd", "discharge_kw"])
        x["date_utc"] = day
        pay_parts.append(x.groupby(["date_utc", "interval_index"], as_index=False).agg(
            realized_incentive_payment_usd=("realized_incentive_payment_usd", "sum"),
            projected_discharge_kw_record_sum=("discharge_kw", "sum")))
    payments = pd.concat(pay_parts, ignore_index=True)

    interval = interval.merge(balance, on=["date_utc", "interval_index"], validate="one_to_one")
    interval = interval.merge(incentive, on=["date_utc", "interval_index"], validate="one_to_one")
    interval = interval.merge(payments, on=["date_utc", "interval_index"], validate="one_to_one")
    interval["effective_paid_incentive_USD_per_grid_discharge_kWh"] = np.where(
        interval.discharge_grid_kWh > 0,
        interval.realized_incentive_payment_usd / interval.discharge_grid_kWh, np.nan)
    interval.to_csv(OUT / "Figures_03_10_Interval_Profiles.csv", index=False)

    # Retain the already executed native AC checks separately; they cover only
    # representative snapshots, never the complete frozen test horizon.
    ac = pd.read_csv(EXPERIMENTS / "Frozen_Test_Native_AC_Snapshots.csv")
    ac_balance_max = None
    ac_cases = len(ac)
    if "active_power_balance_residual_MW" in ac:
        ac["absolute_active_power_balance_residual_MW"] = ac.active_power_balance_residual_MW.abs()
        ac.to_csv(OUT / "Figure04_Representative_Native_AC_Balance.csv", index=False)
        ac_balance_max = float(ac.absolute_active_power_balance_residual_MW.max())

    daily = interval.groupby("date_utc", as_index=False).agg(
        charge_grid_kWh=("charge_grid_kWh", "sum"), discharge_grid_kWh=("discharge_grid_kWh", "sum"),
        peak_mapped_system_load_MW=("system_load_with_EV_MW_mapped", "max"),
        peak_mapped_nonEV_load_MW=("nonEV_demand_MW_mapped", "max"),
        peak_charge_only_counterfactual_MW=("system_load_charge_only_counterfactual_MW_mapped", "max"),
        peak_reduction_due_to_realized_discharge_MW=("peak_reduction_due_to_realized_discharge_MW", "max"),
        renewable_injection_MWh_mapped=("renewable_injection_MW_mapped", lambda x: float(x.sum() * .25)),
        mean_raw_balance_residual=("power_balance_residual", "mean"),
        max_abs_raw_balance_residual=("power_balance_residual", lambda x: float(x.abs().max())),
        total_realized_incentive_payment_USD=("realized_incentive_payment_usd", "sum"),
        mean_raw_incentive_logit=("raw_incentive_logit_mean", "mean"),
        min_realized_budget_remaining_USD=("realized_budget_remaining_usd", "min"),
        mean_paid_incentive_rate_USD_per_kWh=("effective_paid_incentive_USD_per_grid_discharge_kWh", "mean"))
    daily["peak_reduction_due_to_realized_discharge_MW"] = (
        daily.peak_charge_only_counterfactual_MW - daily.peak_mapped_system_load_MW)
    daily["renewable_curtailment_MWh"] = np.nan
    daily["renewable_utilization_pct"] = np.nan
    daily = daily.merge(dep_summary[["date_utc", "departures", "state_records_available", "satisfied", "missing_state_records", "departure_satisfaction_rate_pct"]], on="date_utc", how="left", validate="one_to_one")
    daily = daily.merge(windows[["date_utc", "power_balance_residual_abs_max", "unserved_arrivals", "total_normalized_objective_mean", "runtime_seconds"]], on="date_utc", how="left", validate="one_to_one")
    daily.to_csv(OUT / "Figures_03_10_Daily_Summary.csv", index=False)

    # Compact daily objective terms. Component units remain exactly as recorded
    # (generic in the source schema, so not reported as dollars or tCO2).
    comp_wide = component.pivot(index="date_utc", columns="component", values="sum_raw_value").reset_index()
    comp_wide.to_csv(OUT / "Figures_03_10_Objective_Daily_Raw_Units.csv", index=False)

    # Figures 3–10. Figure 8 deliberately shows the saved carbon objective
    # proxy, not tCO2; daily emissions are blocked by absent aligned CI data.
    mean_profile = interval.groupby("interval_index", as_index=False).mean(numeric_only=True)
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.plot(mean_profile.interval_index * .25, mean_profile.nonEV_demand_MW_mapped, label="Mapped non-EV demand", lw=1.7)
    ax.plot(mean_profile.interval_index * .25, mean_profile.system_load_with_EV_MW_mapped, label="Demand + realized EV net power", lw=1.7)
    ax.plot(mean_profile.interval_index * .25, mean_profile.system_load_charge_only_counterfactual_MW_mapped, label="Same charging, no discharge (counterfactual)", lw=1.2, ls="--")
    ax.set(xlabel="Hour of day (UTC interval index)", ylabel="Active power (MW)", title="Figure 3. Mapped system load with realized EV dispatch")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FIG / "Figure03_System_Load_and_Peak.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    ax.plot(np.arange(len(balance)) / 96, balance.power_balance_residual, lw=.55, color="#355C7D")
    ax.axhline(0, color="black", lw=.7); ax.set(xlabel="Test day index × 96 intervals", ylabel="Logged balance residual (source unit unspecified)", title="Figure 4. Saved power-balance residuals")
    fig.tight_layout(); fig.savefig(FIG / "Figure04_Power_Balance_Residuals.png"); plt.close(fig)

    fig, axs = plt.subplots(2, 1, figsize=(8.2, 6.2), sharex=True)
    axs[0].plot(mean_profile.interval_index * .25, mean_profile.charge_grid_avg_kW, label="Charging", color="#277DA1")
    axs[0].plot(mean_profile.interval_index * .25, mean_profile.discharge_grid_avg_kW, label="Discharging", color="#F3722C")
    axs[0].set_ylabel("Grid-side interval-average power (kW)"); axs[0].legend(frameon=False)
    axs[1].plot(mean_profile.interval_index * .25, mean_profile.soc_overlap_weighted_mean, color="#43AA8B")
    axs[1].set(xlabel="Hour of day (UTC interval index)", ylabel="Overlap-weighted SOC fraction", title="Realized SOC across recorded active session-intervals")
    fig.suptitle("Figure 5. Charging, discharging and realized SOC profiles"); fig.tight_layout(); fig.savefig(FIG / "Figure05_EV_Power_SOC_Profiles.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    ax.plot(pd.to_datetime(dep_summary.date_utc), dep_summary.departure_satisfaction_rate_pct, marker="o", ms=3, lw=1)
    pooled = 100 * dep.satisfied_with_0p01_SOC_tolerance.sum() / max(1, len(dep))
    ax.axhline(pooled, ls="--", color="#D1495B", label=f"Pooled {pooled:.2f}% (all assigned departures)")
    ax.set(ylabel="Departures meeting target within 0.01 SOC", title="Figure 6. Departure SOC satisfaction", ylim=(0, 100)); ax.legend(frameon=False)
    fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(FIG / "Figure06_Departure_SOC_Satisfaction.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    ax.plot(mean_profile.interval_index * .25, mean_profile.renewable_injection_MW_mapped, color="#90BE6D")
    ax.set(xlabel="Hour of day (UTC interval index)", ylabel="Prescribed mapped renewable injection (MW)", title="Figure 7. SimBench renewable profile (fixed injections)")
    ax.text(.01, .97, "Curtailment is not modeled in the saved test dispatch; this is a prescribed profile, not measured utilization.", transform=ax.transAxes, va="top", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "Figure07_Renewable_Profile.png"); plt.close(fig)

    carbon = component[component.component.eq("carbon")].sort_values("date_utc")
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    ax.plot(pd.to_datetime(carbon.date_utc), carbon.sum_raw_value, marker="o", ms=3, lw=.8, color="#577590")
    ax.set(ylabel="Saved carbon objective component (raw units)", title="Figure 8. Carbon objective proxy; daily tCO₂ is unavailable")
    ax.text(.01, .97, "No date/interval-aligned grid carbon-intensity series is present in the saved test inputs.", transform=ax.transAxes, va="top", fontsize=8)
    fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(FIG / "Figure08_Carbon_Objective_Proxy.png"); plt.close(fig)

    econ = component[component.component.isin(["generation_cost", "EV_revenue", "battery_degradation"])].copy()
    piv = econ.pivot(index="date_utc", columns="component", values="sum_raw_value").sort_index()
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    for c in ["generation_cost", "EV_revenue", "battery_degradation"]:
        if c in piv: ax.plot(pd.to_datetime(piv.index), piv[c], label=c.replace("_", " "), lw=1)
    ax.set(ylabel="Saved objective component sum (raw units)", title="Figure 9. Economic and degradation objective terms")
    ax.legend(frameon=False); fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(FIG / "Figure09_Cost_Revenue_Degradation_Proxy.png"); plt.close(fig)

    fig, axs = plt.subplots(3, 1, figsize=(8.2, 7.0), sharex=True)
    axs[0].plot(mean_profile.interval_index * .25, mean_profile.raw_incentive_logit_mean, color="#7B2CBF")
    axs[0].set_ylabel("Mean raw incentive logit")
    axs[1].plot(mean_profile.interval_index * .25, mean_profile.realized_incentive_payment_usd, color="#E09F3E")
    axs[1].set_ylabel("Realized incentive payment (USD/interval)")
    axs[2].plot(mean_profile.interval_index * .25, mean_profile.effective_paid_incentive_USD_per_grid_discharge_kWh, color="#2A9D8F")
    axs[2].set(ylabel="Effective paid USD / discharged kWh", xlabel="Hour of day (UTC interval index)")
    fig.suptitle("Figure 10. Incentive signal and realized payments"); fig.tight_layout(); fig.savefig(FIG / "Figure10_Incentive_Signal_Rate_Payment.png"); plt.close(fig)

    # Pooled departures, exact interval energy, and peak deltas.
    base_peak = daily.peak_mapped_nonEV_load_MW.max()
    total_peak = daily.peak_mapped_system_load_MW.max()
    charge_only_peak = daily.peak_charge_only_counterfactual_MW.max()
    actual_peak_reduction = charge_only_peak - total_peak
    # Exact raw data sums from saved objective components, no inferred currency.
    objsum = component.groupby("component").sum_raw_value.sum().to_dict()
    summary = {
        "frozen_test_windows": len(dates), "frozen_test_intervals": 5088,
        "ledger_rows_scanned": ledger_rows, "session_interval_key_duplication_within_batches": 0,
        "processed_assigned_departures": int(dep.session_id.nunique()),
        "departures_with_state_record": int(dep.state_record_available.sum()),
        "departure_state_records_missing": int((~dep.state_record_available).sum()),
        "satisfied_departures_0p01_SOC_tolerance": int(dep.satisfied_with_0p01_SOC_tolerance.sum()),
        "departure_satisfaction_rate_pct_all_assigned_departures": float(100 * dep.satisfied_with_0p01_SOC_tolerance.mean()),
        "departure_satisfaction_rate_pct_state_observed_only": float(100 * dep.loc[dep.state_record_available, "satisfied_with_0p01_SOC_tolerance"].mean()),
        "unique_test_split_sessions_in_daily_caches": len(test_cache_ids),
        "unique_unassigned_test_split_sessions_in_daily_caches": len(unassigned_test_ids),
        "unserved_arrivals_recorded_by_frozen_test_evaluator": int(windows.unserved_arrivals.sum()),
        "charging_grid_kWh": float(interval.charge_grid_kWh.sum()),
        "discharging_grid_kWh": float(interval.discharge_grid_kWh.sum()),
        "max_abs_grid_charge_energy_minus_power_times_exact_overlap_kWh": max_charge_energy_formula_residual,
        "max_abs_grid_discharge_energy_minus_power_times_exact_overlap_kWh": max_discharge_energy_formula_residual,
        "max_mapped_system_peak_MW": float(total_peak),
        "max_mapped_nonEV_peak_MW": float(base_peak),
        "max_mapped_charge_only_counterfactual_peak_MW": float(charge_only_peak),
        "peak_reduction_due_to_discharge_vs_same_charging_counterfactual_MW": float(actual_peak_reduction),
        "peak_reduction_vs_uncontrolled_baseline": None,
        "peak_reduction_vs_uncontrolled_baseline_missing_input": "No per-interval B1 uncontrolled dispatch for all frozen test dates; saved B1 tables contain daily totals/service, not interval load profiles.",
        "power_balance_residual_source": "Frozen test Objective_History power_balance_residual, as logged; its unit is absent from source schema; native AC balance is only five representative snapshots.",
        "max_abs_logged_power_balance_residual": float(balance.power_balance_residual.abs().max()),
        "native_AC_representative_case_count": ac_cases,
        "max_abs_representative_native_AC_balance_residual_MW": ac_balance_max,
        "renewable_injection_MWh_mapped_all_test_days": float(interval.renewable_injection_MW_mapped.sum() * .25),
        "renewable_utilization_or_curtailment": "Unavailable: fixed prescribed renewable injections; no controllable dispatch/curtailment output was saved.",
        "daily_carbon_tCO2": "Unavailable: no interval-aligned carbon intensity/emission-factor series for grid import.",
        "raw_objective_component_sum_values": objsum,
        "objective_component_units": "The saved source CSV reports generic 'as defined by existing objective component'; actual USD/tCO2 units cannot be verified from these artifacts.",
        "incentive_payment_USD": float(interval.realized_incentive_payment_usd.sum()),
        "effective_paid_incentive_USD_per_discharged_kWh_pooled": float(interval.realized_incentive_payment_usd.sum() / interval.discharge_grid_kWh.sum()) if interval.discharge_grid_kWh.sum() > 0 else None,
        "effective_paid_rate": "Computed per interval only when accepted grid-side discharge energy is positive; no positive discharge means undefined, not zero.",
        "simbench_calendar_mapping": "2016 same month/day, 15-minute profiles, matching existing representative AC workflow; provisional and not observed 2025 data.",
        "raw_data_modified": False,
    }
    (OUT / "Figures_03_10_Results_Summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    availability = pd.DataFrame([
        ["System peak demand", "Calculated from existing mapped non-EV load plus saved EV dispatch", "Same-month/day 2016 SimBench mapping; not observed 2025 demand"],
        ["Peak reduction vs uncontrolled B1", "BLOCKED", "B1 per-interval power/load profile absent; daily B1 total energy cannot identify peak"],
        ["Peak reduction due to realized discharge", "Calculated counterfactual", "Same saved charging schedule with discharging removed; not an independent policy experiment"],
        ["Power balance", "Logged model residuals available; unit unspecified", "Native AC balance available only for representative saved snapshots"],
        ["Charge/discharge/SOC profiles", "Calculated from saved session-interval ledger", "Grid energy fields already incorporate exact overlap; no second overlap multiplier applied"],
        ["Departure satisfaction", "Recalculated from assigned test departures and last realized SOC", "Target tolerance 0.01 SOC; missing states separately counted"],
        ["Renewable profile", "Mapped prescribed injections calculated", "No controllable renewable dispatch in frozen test; curtailment unavailable"],
        ["Daily emissions tCO2", "BLOCKED", "Aligned grid carbon intensity/emission factor and verified interval grid imports absent"],
        ["Generation cost / EV revenue / degradation", "Saved raw objective component sums extracted", "Units generic in source; cannot label as USD or verified wear cost"],
        ["Incentive signal/payment", "Raw logits and realized USD payment extracted; effective paid USD/kWh where discharge>0", "No direct incentive-rate output; logits do not equal realized rates"],
    ], columns=["metric", "status", "boundary_or_missing_input"])
    availability.to_csv(OUT / "Figures_03_10_Data_Availability.csv", index=False)
    print(json.dumps({"summary": summary, "outputs": [str(p) for p in [
        OUT / "Figures_03_10_Interval_Profiles.csv", OUT / "Figures_03_10_Daily_Summary.csv",
        OUT / "Figure06_Departure_SOC_Records.csv", OUT / "Figures_03_10_Objective_Component_Values.csv",
        OUT / "Figures_03_10_Objective_Daily_Raw_Units.csv", OUT / "Figures_03_10_Data_Availability.csv",
        OUT / "Figures_03_10_Results_Summary.json", *sorted(FIG.glob("*.png"))]], "figures": 8}, indent=2))


if __name__ == "__main__":
    main()
