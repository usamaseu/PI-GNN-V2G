from pathlib import Path
import importlib.util

def load_existing_fairness_module(path):
    p=Path(path); spec=importlib.util.spec_from_file_location('existing_fairness',p); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod
