"""Fingerprint of the simulator that `docs/demo_data.json` was built from.

The GitHub Pages site is a viewer: every number it shows comes from `docs/demo_data.json`, which
`scripts/build_demo_data.py` produces by running the real simulator. This module answers one question:
was that file built from the simulator source that is in the repository now?

    python scripts/demo_fingerprint.py           # print the fingerprint of the current source
    python scripts/demo_fingerprint.py --check   # exit 1 if docs/demo_data.json was built from other source

Standard library only, so it runs before the package is installed (for example in the Pages workflow).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_DATA = REPO_ROOT / "docs" / "demo_data.json"


def fingerprint_files(repo_root: Path = REPO_ROOT) -> list[Path]:
    """Every file that decides what the demo data contains: the package source and the build script."""
    pkg = repo_root / "src" / "drivecycle_gen"
    files = [p for p in pkg.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".md")]
    # macOS writes "._name" companion files on some external drives; they are not source.
    files = [p for p in files if not p.name.startswith("._") and p.name != ".DS_Store"]
    files.append(repo_root / "scripts" / "build_demo_data.py")
    return sorted(files, key=lambda p: p.relative_to(repo_root).as_posix())


def backend_fingerprint(repo_root: Path = REPO_ROOT) -> str:
    """SHA-256 over the relative path and content of each source file (line endings normalised)."""
    h = hashlib.sha256()
    for path in fingerprint_files(repo_root):
        h.update(path.relative_to(repo_root).as_posix().encode())
        h.update(b"\0")
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
        h.update(b"\0")
    return h.hexdigest()


def check_demo_data(repo_root: Path = REPO_ROOT, demo_data: Path | None = None) -> tuple[bool, str]:
    """Return (is_current, message) for the committed demo data."""
    path = demo_data or (repo_root / "docs" / "demo_data.json")
    current = backend_fingerprint(repo_root)
    try:
        recorded = json.loads(path.read_text()).get("backend_fingerprint")
    except (OSError, ValueError) as exc:
        return False, f"cannot read {path}: {exc}"
    if recorded == current:
        return True, f"{path.name} matches the simulator source ({current[:12]})."
    return False, (
        f"{path.name} was built from simulator source {str(recorded)[:12]}, but the source is now {current[:12]}. "
        "The published demo would show results the current simulator does not produce. "
        "Rebuild it with: python scripts/build_demo_data.py"
    )


def main(argv: list[str]) -> int:
    if "--check" in argv:
        ok, message = check_demo_data()
        print(message, file=sys.stdout if ok else sys.stderr)
        return 0 if ok else 1
    print(backend_fingerprint())
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
