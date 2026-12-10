"""Regenerate sensitivity summaries/figures from already executed AC result CSVs."""
from pathlib import Path
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(os.environ.get("PIGNN_V2G_ROOT", Path(__file__).resolve().parents[2])) / "33_Final_Result_Extraction"
FIG = ROOT / "Figures_11_17"

def main():
    u = pd.read_csv(ROOT / "Figure15_Forecast_Uncertainty_AC_Sensitivity.csv")
    a = pd.read_csv(ROOT / "Figure16_EV_Adoption_AC_Sensitivity.csv")
    g = pd.read_csv(ROOT / "Figure17_Grid_Upgrade_AC_Sensitivity.csv")
    summary15 = u.groupby(["case", "uncertainty_bound"], dropna=False).agg(
        runs=("converged", "size"), convergence_rate=("converged", "mean"),
        mean_max_transformer_loading_pct=("max_transformer_loading_pct", "mean"),
        p95_max_transformer_loading_pct=("max_transformer_loading_pct", lambda s: s.quantile(.95)),
        max_transformer_loading_pct=("max_transformer_loading_pct", "max"),
        mean_voltage_violations=("voltage_violation_count", "mean"),
        mean_line_overloads=("line_overload_count", "mean"),
        mean_transformer_overloads=("transformer_overload_count", "mean"),
        mean_losses_mw=("total_losses_mw", "mean"), mean_external_grid_mw=("external_grid_mw", "mean"),
        mean_renewable_injected_mw=("renewable_injected_mw", "mean"),
        electrically_feasible_rate=("electrical_feasible", "mean")).reset_index()
    summary15.to_csv(ROOT / "Figure15_Uncertainty_Summary.csv", index=False)
    summary16 = a.groupby("registered_ev_population").agg(
        snapshots=("converged", "size"), convergence_rate=("converged", "mean"),
        mean_external_grid_mw=("external_grid_mw", "mean"), max_external_grid_mw=("external_grid_mw", "max"),
        mean_max_transformer_loading_pct=("max_transformer_loading_pct", "mean"),
        max_transformer_loading_pct=("max_transformer_loading_pct", "max"),
        mean_losses_mw=("total_losses_mw", "mean"), mean_renewable_injected_mw=("renewable_injected_mw", "mean"),
        electrically_feasible_rate=("electrical_feasible", "mean")).reset_index()
    summary16.to_csv(ROOT / "Figure16_Adoption_Summary.csv", index=False)
    summary17 = g.groupby("capacity_multiplier").agg(
        snapshots=("converged", "size"), convergence_rate=("converged", "mean"),
        mean_transformer_loading_pct=("max_transformer_loading_pct", "mean"),
        mean_transformer_effective_capacity_utilization_pct=("max_transformer_effective_capacity_utilization_pct", "mean"),
        max_transformer_loading_pct=("max_transformer_loading_pct", "max"),
        mean_line_loading_pct=("max_line_loading_pct", "mean"),
        mean_transformer_overloads=("transformer_overload_count", "mean"),
        mean_line_overloads=("line_overload_count", "mean"), mean_losses_mw=("total_losses_mw", "mean"),
        mean_voltage_violations=("voltage_violation_count", "mean"),
        mean_capex_proxy_usd=("total_capex_proxy_usd", "mean")).reset_index()
    summary17.to_csv(ROOT / "Figure17_Upgrade_Summary.csv", index=False)

    plt.rcParams.update({"figure.dpi": 140, "savefig.dpi": 300, "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    q = summary15.loc[summary15.case.eq("PI_GNN_V2G_fixed_dispatch")].sort_values("uncertainty_bound")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    axes[0].plot(q.uncertainty_bound*100, q.p95_max_transformer_loading_pct, "o-", color="#2864a5")
    axes[0].set(xlabel="Bounded profile perturbation (%)", ylabel="P95 maximum transformer loading (%)", title="Upper-tail thermal loading")
    axes[1].plot(q.uncertainty_bound*100, q.mean_losses_mw, "o-", color="#e07a24")
    axes[1].set(xlabel="Bounded profile perturbation (%)", ylabel="Mean AC losses (MW)", title="Native AC losses")
    axes[2].plot(q.uncertainty_bound*100, q.electrically_feasible_rate*100, "o-", color="#4b8b54")
    axes[2].set(xlabel="Bounded profile perturbation (%)", ylabel="AC snapshot feasibility (%)", title="Voltage + thermal limits", ylim=(-3, 103))
    fig.suptitle("Figure 15 — Fixed-dispatch native AC stress test\n4 selected snapshots; simulated bounded uncertainty, not forecast-aware control")
    fig.tight_layout(); fig.savefig(FIG / "Figure15_Forecast_Uncertainty_Sensitivity.png", bbox_inches="tight"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    axes[0].plot(summary16.registered_ev_population, summary16.max_external_grid_mw, "o-", color="#2864a5")
    axes[0].set(xlabel="Registered EV population (synthetic scaling)", ylabel="Maximum external-grid import (MW)", title="Representative peak import")
    axes[1].plot(summary16.registered_ev_population, summary16.max_transformer_loading_pct, "o-", color="#a33e52")
    axes[1].set(xlabel="Registered EV population (synthetic scaling)", ylabel="Maximum transformer loading (%)", title="Maximum transformer loading")
    fig.suptitle("Figure 16 — EV adoption sensitivity\n24,000-EV case uses a proportional synthetic cohort, not new sessions")
    fig.tight_layout(); fig.savefig(FIG / "Figure16_EV_Adoption_Sensitivity.png", bbox_inches="tight"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    axes[0].plot(summary17.capacity_multiplier, summary17.mean_transformer_effective_capacity_utilization_pct, "o-", color="#2864a5")
    axes[0].set(xlabel="Thermal capacity limit multiplier", ylabel="Mean utilization of upgraded capacity (%)", title="Transformer thermal capacity")
    axes[1].plot(summary17.capacity_multiplier, summary17.mean_capex_proxy_usd/1e6, "o-", color="#e07a24")
    axes[1].set(xlabel="Thermal capacity limit multiplier", ylabel="Mean historical capex proxy (million USD)", title="Illustrative upgrade cost")
    fig.suptitle("Figure 17 — Capacity-rating sensitivity\nImpedance unchanged: no modeled loss reduction or optimal investment point")
    fig.tight_layout(); fig.savefig(FIG / "Figure17_Grid_Upgrade_Sensitivity.png", bbox_inches="tight"); plt.close(fig)

    matrix_path = ROOT / "Manuscript_Final_Completion_Matrix.csv"
    matrix = pd.read_csv(matrix_path)
    q30 = q.loc[q.uncertainty_bound.eq(.30)].iloc[0]
    g25 = summary17.loc[summary17.capacity_multiplier.eq(1.25)].iloc[0]
    updates = {
        "Figure 15": (f"Fixed-dispatch native AC stress replay; 128 AC cases total. At bounded ±30%, P95 maximum transformer loading {q30.p95_max_transformer_loading_pct:.2f}%, mean AC losses {q30.mean_losses_mw:.4f} MW, electrical feasibility 0%. No forecast-aware model response, curtailment, or net benefit.", "Describe as exploratory fixed-dispatch stress testing; remove unsupported forecast-aware feasibility, renewable-utilization and net-benefit claims."),
        "Figure 16": (f"12 representative AC cases across 16k/20k/24k registered-EV aggregate scaling. At 24k: mean/max external-grid import {summary16.loc[summary16.registered_ev_population.eq(24000), 'mean_external_grid_mw'].iloc[0]:.3f}/{summary16.loc[summary16.registered_ev_population.eq(24000), 'max_external_grid_mw'].iloc[0]:.3f} MW; max transformer loading {summary16.loc[summary16.registered_ev_population.eq(24000), 'max_transformer_loading_pct'].iloc[0]:.2f}%; feasible snapshot rate {summary16.loc[summary16.registered_ev_population.eq(24000), 'electrically_feasible_rate'].iloc[0]*100:.1f}%. Added 4k cohort is synthetic proportional injection; 75% home mapping absent.", "Label as aggregate synthetic load sensitivity; no individual service, carbon or renewable-utilization claim."),
        "Figure 17": (f"12 representative AC cases; thermal limit multipliers 1.00/1.25/1.50. At 1.25: mean upgraded transformer capacity utilization {g25.mean_transformer_effective_capacity_utilization_pct:.2f}%, capex proxy ${g25.mean_capex_proxy_usd:,.0f}, AC losses {g25.mean_losses_mw:.4f} MW (unchanged by construction), zero transformer overloads in this selected sample.", "Present as rating-only sensitivity and historical cost proxy; no physical loss reduction or 25% economic optimum claim without local costs, impedance redesign and re-optimized dispatch.")}
    files = ("Figure15_17_Scenario_Configuration.json; Figure15_Forecast_Uncertainty_AC_Sensitivity.csv; Figure16_EV_Adoption_AC_Sensitivity.csv; Figure17_Grid_Upgrade_AC_Sensitivity.csv; Figures15_17_Execution_Summary.json; Figures_11_17/Figure15_Forecast_Uncertainty_Sensitivity.png; Figures_11_17/Figure16_EV_Adoption_Sensitivity.png; Figures_11_17/Figure17_Grid_Upgrade_Sensitivity.png")
    for item, (actual, action) in updates.items():
        mask = matrix.original_item.astype(str).eq(item)
        matrix.loc[mask, "actual_extracted_performance_values"] = actual
        matrix.loc[mask, "numerical_difference"] = "Not directly comparable: executed sensitivity metrics/protocol differ from original reported metric definitions."
        matrix.loc[mask, "supporting_data_files"] = files
        matrix.loc[mask, "status"] = "partially supported"
        matrix.loc[mask, "minimum_action_required"] = action
    matrix.to_csv(matrix_path, index=False)
    print(summary15.to_string(index=False))
    print(summary16.to_string(index=False))
    print(summary17.to_string(index=False))

if __name__ == "__main__":
    main()
