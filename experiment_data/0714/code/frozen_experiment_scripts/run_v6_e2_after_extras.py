from __future__ import annotations

import json
from pathlib import Path
import subprocess
import time


def find_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pyproject.toml").exists() and (parent / "database").exists():
            return parent
    raise RuntimeError("Could not locate project root")


ROOT = find_root()
PYTHON = "python"
EXTRAS_DONE = ROOT / "supplement_results_v6/formal_extras/all_done.json"
E2_DONE = ROOT / "supplement_results_v6/formal_e2/all_done.json"
STATE = ROOT / "supplement_results_v6/runs/after_extras_state.jsonl"


def record(event: str, **payload) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "event": event, **payload}
    with STATE.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(row, flush=True)


def main() -> None:
    if E2_DONE.exists():
        record("e2_already_done")
        return
    record("waiting_for_extras")
    while not EXTRAS_DONE.exists():
        time.sleep(30)
    status = json.loads(EXTRAS_DONE.read_text(encoding="utf-8"))
    if status.get("status") != "all_done":
        raise RuntimeError(f"Extras completion marker is invalid: {status}")
    record("extras_done", marker=str(EXTRAS_DONE.relative_to(ROOT)))
    command = [PYTHON, "supplement_experiments_20260713/scripts/run_v6_formal_e2.py"]
    record("e2_start", command=command)
    code = subprocess.run(command, cwd=ROOT, check=False).returncode
    if code != 0:
        record("e2_failed", returncode=code)
        raise SystemExit(code)
    if not E2_DONE.exists():
        raise RuntimeError("E2 process exited without all_done.json")
    record("e2_done", marker=str(E2_DONE.relative_to(ROOT)))


if __name__ == "__main__":
    main()
