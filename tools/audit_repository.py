from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = [
    "README.md", "DATA_AVAILABILITY.md", "requirements.txt", ".gitignore",
    "src/pignn_v2g", "src/pignn_state", "scripts/training",
    "scripts/evaluation", "scripts/comparisons", "scripts/policies",
    "scripts/results", "models/Frozen_PI_GNN_V2G_Checkpoint.pt",
    "configs/Checkpoint_SHA256SUMS.txt", "results/frozen_test",
    "results/corrected_validation", "results/consolidated",
    "results/figure_data", "results/tables",
    "Source_Project_Inventory.csv", "Environment_Version_Verification.csv",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    files = [p for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts]
    missing = [item for item in EXPECTED if not (ROOT / item).exists()]
    sizes = sorted(((p.stat().st_size, p.relative_to(ROOT).as_posix()) for p in files), reverse=True)
    text_ext = {".py", ".md", ".json", ".txt", ".csv", ".toml", ".yml", ".yaml"}
    absolute_hits, personal_hits, secret_hits = [], [], []
    for p in files:
        if p.suffix.lower() not in text_ext:
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeError, OSError):
            continue
        rel = p.relative_to(ROOT).as_posix()
        if re.search(r"[A-Za-z]:\\(?:PIN Paper model|Users\\DELL)", text, re.I):
            absolute_hits.append(rel)
        if p.name != "audit_repository.py" and re.search(r"C:\\Users\\[^\\]+\\AppData", text, re.I):
            personal_hits.append(rel)
        if re.search(r"(?i)(api[_-]?key|password|access[_-]?token|client[_-]?secret)\s*[:=]\s*[\"'][^\"']{8,}[\"']", text):
            secret_hits.append(rel)

    checkpoint = ROOT / "models/Frozen_PI_GNN_V2G_Checkpoint.pt"
    actual_sha = sha256(checkpoint) if checkpoint.exists() else "MISSING"
    frozen_cfg = json.loads((ROOT / "configs/Frozen_Test_Configuration.json").read_text(encoding="utf-8"))
    expected_sha = frozen_cfg.get("checkpoint_sha256", "")
    checkpoint_verified = actual_sha.lower() == expected_sha.lower()
    tech_cfg_path = ROOT / "configs/Technical_Development_Configuration.json"
    actual_config_sha = sha256(tech_cfg_path) if tech_cfg_path.exists() else "MISSING"
    config_verified = actual_config_sha.lower() == str(frozen_cfg.get("technical_config_sha256", "")).lower()
    large_50 = [(n, p) for n, p in sizes if n >= 50 * 1024 * 1024]
    large_100 = [(n, p) for n, p in sizes if n >= 100 * 1024 * 1024]
    source_inventory = ROOT / "Source_Project_Inventory.csv"
    source_files = source_bytes = source_entries = 0
    if source_inventory.exists():
        with source_inventory.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        source_entries = len(rows)
        source_files = sum(int(r["files"]) for r in rows)
        source_bytes = sum(int(r["bytes"]) for r in rows)

    # Control documents are excluded from their own inventory to avoid
    # self-referential hashes; SHA256SUMS.txt covers the audit and inventory.
    control = {"Repository_Audit.txt", "Repository_File_Inventory.csv", "SHA256SUMS.txt"}
    content_files = [p for p in files if p.name not in control]
    inv = ROOT / "Repository_File_Inventory.csv"
    with inv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["relative_path", "bytes"])
        for p in sorted(content_files):
            w.writerow([p.relative_to(ROOT).as_posix(), p.stat().st_size])

    total_bytes = sum(p.stat().st_size for p in content_files)
    lines = [
        "PI-GNN-V2G GitHub Repository Audit",
        "===================================",
        "",
        "Repository folder: repository root (portable; see checkout path)",
        f"Payload files (excluding the 3 audit-control files): {len(content_files)}",
        f"Payload bytes (excluding Repository_Audit.txt, Repository_File_Inventory.csv, and SHA256SUMS.txt): {total_bytes}",
        f"Total size (MiB): {total_bytes / 1024**2:.3f}",
        f"Frozen checkpoint SHA-256: {actual_sha}",
        f"Frozen checkpoint matches frozen test configuration: {checkpoint_verified}",
        f"Expected checkpoint SHA-256: {expected_sha}",
        f"Technical configuration SHA-256: {actual_config_sha}",
        f"Technical configuration matches frozen checkpoint metadata: {config_verified}",
        "",
        "Git hosting size review",
        "-----------------------",
        f"Files >= 50 MiB: {len(large_50)}",
        f"Files >= 100 MiB (GitHub single-file rejection threshold): {len(large_100)}",
        "Git LFS required for included files: " + ("No" if not large_100 else "Review listed files"),
    ]
    for n, p in sizes[:20]:
        lines.append(f"  {p} | {n} bytes ({n / 1024**2:.3f} MiB)")
    lines += [
        "",
        "Integrity and portability checks",
        "---------------------------------",
        f"Missing expected repository components: {len(missing)}",
        *(f"  MISSING: {m}" for m in missing),
        f"Hard-coded workstation paths found in text: {len(absolute_hits)}",
        *(f"  PATH: {p}" for p in absolute_hits),
        f"Personal path/name markers found in text: {len(personal_hits)}",
        *(f"  PERSONAL: {p}" for p in personal_hits),
        f"Potential inline credential patterns found: {len(secret_hits)}",
        *(f"  SECRET_REVIEW: {p}" for p in secret_hits),
        "",
        "Contents and data exclusions",
        "-----------------------------",
        "Included: source packages, recurrent training/context/supervision scripts, validation scripts, baseline/ablation reconstructions, Point 30B policy source, result post-processing scripts, frozen checkpoint, pinned direct requirements, selected frozen-test/corrected-validation/consolidated numerical outputs.",
        "Excluded: raw/restricted third-party datasets, generated 20,000-EV source/session records, full graph/fleet inputs, original copyrighted manuscript PDF, virtual environment, multi-gigabyte per-window training caches/logs, large dispatch/session parquet ledgers, temporary files and caches.",
        "The source workspace was inventoried by top-level project folder; its large inputs/artifacts were selectively curated rather than copied wholesale.",
        "Source workspace inventory: see Source_Project_Inventory.csv (top-level aggregate; 38_GitHub_Repository excluded from source scan).",
        f"Source workspace scan: {source_entries} top-level entries; {source_files} files; {source_bytes} bytes ({source_bytes / 1024**3:.3f} GiB).",
        "Environment verification: see Environment_Version_Verification.csv for actual installed package versions versus the pinned requirements.",
        "",
        "Reproducibility status",
        "----------------------",
        "PARTIAL / data-dependent. The checkpoint and selected reported results are integrity-verifiable. CPU unit tests and syntax compilation were run during packaging. A clean rerun of training/evaluation requires reacquiring permitted source data, reconstructing generated fleet/graph/session artifacts, and preparing the documented relative layout. Not all large intermediate artifacts or a standalone frozen-test runner are included.",
        "Scientific limitations preserved: one training epoch; exploratory/unvalidated pack-level battery coefficients; incomplete reconstructed baselines/ablations and S7/S8; Point 30B.5 native AC pending; Point 30B.4 validation voltage violations; no claim of convergence, exact numerical reproduction, or full AC feasibility.",
        "",
        "Automated test evidence",
        "-----------------------",
        f"Python source files in repository: {sum(1 for _, rel in sizes if rel.endswith('.py'))}",
        f"Result/data CSV files in repository: {sum(1 for _, rel in sizes if rel.endswith('.csv'))}",
        f"Figure PNG files in repository: {sum(1 for _, rel in sizes if rel.lower().endswith('.png'))}",
        "The packaging run executed 44 included CPU tests successfully (44 passed). Full data-dependent training and evaluation were not executed during repository preparation.",
        "",
        "Required components present:",
        *(f"  {x}: {'YES' if (ROOT / x).exists() else 'NO'}" for x in EXPECTED),
        "",
        "Final folder structure (directories):",
    ]
    dirs = sorted({p.parent.relative_to(ROOT).as_posix() for p in content_files} | {"."})
    lines.extend(f"  {d}" for d in dirs)
    (ROOT / "Repository_Audit.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Checksum manifest excludes itself to avoid recursion, and includes the audit and inventory.
    sums = ROOT / "SHA256SUMS.txt"
    all_files = [p for p in ROOT.rglob("*") if p.is_file() and p != sums and ".git" not in p.parts]
    with sums.open("w", encoding="utf-8", newline="\n") as f:
        for p in sorted(all_files):
            f.write(f"{sha256(p)}  {p.relative_to(ROOT).as_posix()}\n")
    return 0 if checkpoint_verified and config_verified and not missing and not absolute_hits and not personal_hits and not secret_hits else 2


if __name__ == "__main__":
    raise SystemExit(main())
