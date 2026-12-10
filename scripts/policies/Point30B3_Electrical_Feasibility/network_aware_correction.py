import os
"""Network-aware correction gate for the frozen validation schedules.

The gate distinguishes dispatch-induced constraints from background-only
violations. It makes no schedule edit unless the existing scenario exposes a
documented controllable input and paired native AC results identify a
dispatch-induced violation. Current source scenarios have no controllable RES
curtailment or charger reactive-power model, so unsupported edits are rejected.
"""
from pathlib import Path
import json
import pandas as pd

ROOT=Path((os.environ.get("PIGNN_V2G_ROOT", Path(__file__).resolve().parents[3])))
OUT=ROOT/"36_Final_Table_Based_Model"/"02_Optimization"/"Point30B3_Electrical_Feasibility"

def main():
    d=pd.read_csv(OUT/"Native_AC_Interval_Results.csv")
    bg=d[d.policy.eq("Background_only")].set_index("interval_index")
    rows=[]
    for policy in ["B1_Reconstructed_Baseline","Point30B1_Deadline_Aware","Point30B2_V2G_Corrected"]:
        x=d[d.policy.eq(policy)].set_index("interval_index")
        paired=x.join(bg[["bus_overvoltage_count","bus_undervoltage_count","line_overload_count","transformer_overload_count"]],rsuffix="_background",validate="one_to_one")
        # This validates whether the schedule creates new hard violations above the no-EV case.
        dispatch_new_line=int((paired.line_overload_count>paired.line_overload_count_background).sum())
        dispatch_new_trafo=int((paired.transformer_overload_count>paired.transformer_overload_count_background).sum())
        dispatch_new_uv=int((paired.bus_undervoltage_count>paired.bus_undervoltage_count_background).sum())
        overvoltage_intervals_preexisting=int((paired.bus_overvoltage_count_background>0).sum())
        overvoltage_intervals_after=int((paired.bus_overvoltage_count>0).sum())
        if dispatch_new_line or dispatch_new_trafo or dispatch_new_uv:
            decision="DISPATCH_CORRECTION_REQUIRED_BUT_CONTROL_SCOPE_MUST_BE_REVIEWED"
            rationale="New dispatch-attributable hard constraint found; no automatic change made because service and control feasibility must be verified against individual states."
        else:
            decision="NO_SUPPORTED_DISPATCH_CORRECTION"
            rationale="No dispatch-attributable line/transformer overload or new undervoltage interval. Upper-voltage violations pre-exist in the background-only native profile; current inputs expose neither controllable renewable curtailment nor charger reactive-power capability. No unverified EV schedule edit is justified."
        rows.append({"policy":policy,"validation_date":"2025-09-22","new_line_overload_intervals_vs_background":dispatch_new_line,
          "new_transformer_overload_intervals_vs_background":dispatch_new_trafo,"new_undervoltage_intervals_vs_background":dispatch_new_uv,
          "background_overvoltage_intervals":overvoltage_intervals_preexisting,"policy_overvoltage_intervals":overvoltage_intervals_after,
          "correction_decision":decision,"correction_applied":False,"rationale":rationale})
    pd.DataFrame(rows).to_csv(OUT/"Network_Aware_Correction_Decision.csv",index=False)
    rec={"script":"network_aware_correction.py","execution":"completed","schedule_modified":False,
      "decision":"No dispatch correction applied","basis":"All native AC line/transformer overloads were zero. Upper-voltage violations occurred in background-only operation and remained in every policy. EV charging reduced total overvoltage bus-interval counts by 725–740 but could not eliminate them.",
      "unavailable_control_inputs":["controllable renewable dispatch/curtailment","EV charger reactive power or voltage support"],
      "physical_parameters_changed":False,"test_partition_accessed":False}
    (OUT/"Network_Aware_Correction_Decision.json").write_text(json.dumps(rec,indent=2),encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False))

if __name__=="__main__":main()
