"""Check a research snapshot without a GPU, network connection or provider data."""
from pathlib import Path
import argparse
import csv
import hashlib
import os
import subprocess
import sys

STUDY = Path(__file__).resolve().parent
CORE = (
    "check.py",
    "diagnostics/check_tables.py",
    "registration/check_protocol.py",
    "evaluation/verify_scoring.py",
    "one_view/check_single.py",
    "follow_checks/check_diagnostics.py",
    "follow_inputs/verify_roster.py",
    "carrier_tests/carrier_check.py",
    "audit_protocol/verify_audit.py",
    "audit_inputs/verify_enrollment.py",
    "audit_decisions/verify_choices.py",
    "audit_results/verify_results.py",
    "evidence/replay_evidence.py",
)
NUMERICAL = (
    "primary/replay.py",
    "follow_result/replay_one.py",
    "audit_protocol/test_envelope.py",
    "audit_protocol/test_survey.py",
)
# Only the synthetic integration test needs the combined module search path.
SEARCH = (
    "one_view", "registration", "evaluation", "records/core", "records",
    "follow_checks", "follow_inputs", "audit_protocol", "audit_inputs",
    "audit_cutoff", "audit_windows", "carrier_tests", "audit_results", "evidence",
)


def check_downloads(folder, tag=None):
    with (STUDY / "archives.csv").open("r", encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({r["file"] for r in rows}) > 0
    chosen = [r for r in rows if tag is None or r["tag"] == tag]
    if not chosen:
        raise ValueError("Unknown release tag")
    found = 0
    for row in chosen:
        name = row["file"]
        assert name == Path(name).name and name.endswith(".zip")
        file = folder / name
        if not file.is_file() and tag is None:
            continue
        with file.open("rb") as data:
            actual = hashlib.file_digest(data, "sha256").hexdigest()
        if actual != row["sha256"]:
            raise ValueError("Checksum mismatch for " + name)
        print("verified", name, flush=True)
        found += 1
    if not found:
        raise FileNotFoundError("No listed archive found in " + str(folder))
    print(f"Verified {found} of {len(chosen)} listed files. Unlisted files were ignored.")


def run(path):
    env = dict(os.environ, PYTHONUTF8="1", PYTHONPATH="", PYTHONOPTIMIZE="",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    if path == "audit_protocol/test_survey.py":
        extra = [str(STUDY / p) for p in SEARCH]
        if os.environ.get("PYTHONPATH"):
            extra.append(os.environ["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(extra)
    proc = subprocess.run([sys.executable, "-B", str(STUDY / path)],
                          cwd=STUDY.parent, env=env, capture_output=True,
                          text=True, encoding="utf8", errors="replace")
    if proc.returncode:
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
        raise SystemExit("Failed at " + path)
    print("pass", path, flush=True)


def main():
    if not __debug__ or sys.version_info < (3, 11):
        raise RuntimeError("Use Python 3.11+ with assertions enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--numerical", action="store_true",
                        help="Also replay the two field decisions and test synthetic rankings.")
    parser.add_argument("--archives", type=Path, metavar="FOLDER",
                        help="Only check ZIP archives, by filename and SHA-256.")
    parser.add_argument("--tag", help="Require every listed ZIP for this release.")
    a = parser.parse_args()
    if a.archives:
        if a.numerical:
            parser.error("Use --numerical separately from --archives.")
        check_downloads(a.archives, a.tag)
        return
    if a.tag:
        parser.error("--tag requires --archives.")
    tasks = CORE + (NUMERICAL if a.numerical else ())
    for script in tasks:
        run(script)
    print(f"{len(tasks)} checks passed. No provider data read and no networks retrained.")


if __name__ == "__main__":
    main()
