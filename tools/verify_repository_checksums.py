from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "SHA256SUMS.txt"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    entries: dict[str, str] = {}
    malformed: list[str] = []
    for line_no, line in enumerate(MANIFEST.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            expected, relative = line.split("  ", 1)
            path = Path(relative)
            if path.is_absolute() or ".git" in path.parts or relative == "SHA256SUMS.txt":
                raise ValueError("entry violates manifest scope")
            if relative in entries:
                raise ValueError("duplicate path")
            entries[relative] = expected.lower()
        except ValueError as exc:
            malformed.append(f"line {line_no}: {exc}")

    actual_paths = {
        path.relative_to(ROOT).as_posix()
        for path in ROOT.rglob("*")
        if path.is_file() and ".git" not in path.parts and path != MANIFEST
    }
    missing = sorted(actual_paths - entries.keys())
    stale = sorted(entries.keys() - actual_paths)
    mismatched = []
    for relative, expected in entries.items():
        path = ROOT / Path(relative)
        if path.is_file() and sha256(path) != expected:
            mismatched.append(relative)

    print(f"manifest entries: {len(entries)}")
    print(f"malformed/duplicate/scope errors: {len(malformed)}")
    print(f"missing manifest entries: {len(missing)}")
    print(f"stale manifest entries: {len(stale)}")
    print(f"hash mismatches: {len(mismatched)}")
    for item in malformed + missing + stale + mismatched:
        print(item)
    return 1 if malformed or missing or stale or mismatched else 0


if __name__ == "__main__":
    sys.exit(main())
