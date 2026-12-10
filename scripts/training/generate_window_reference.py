"""Generate/cache the independent no-V2G training reference for one UTC day.

References are date- and input-hash keyed by training_window_context_builder;
this CLI never reads validation or frozen test windows.
"""
from __future__ import annotations
import argparse
from training_window_context_builder import build_training_window_context, permitted_training_dates

def main() -> None:
    p=argparse.ArgumentParser()
    p.add_argument("date", help="UTC date from the usable training manifest (YYYY-MM-DD)")
    a=p.parse_args()
    if a.date not in permitted_training_dates():
        raise SystemExit(f"Refusing non-training or unusable date: {a.date}")
    c=build_training_window_context(a.date,generate_reference=True)
    print({"date_utc":c.date_utc,"training_only":True,"reference_rows":len(c.reference_dispatch),
           "reference_cache_directory":str(c.reference_dir),"provenance":c.provenance})

if __name__=="__main__":main()
