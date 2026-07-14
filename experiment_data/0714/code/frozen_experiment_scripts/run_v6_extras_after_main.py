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
MAIN_DONE = ROOT / "supplement_results_v6/formal_main_rdd/all_done.json"
EXTRAS_DONE = ROOT / "supplement_results_v6/formal_extras/all_done.json"
STATE = ROOT / "supplement_results_v6/runs/after_main_state.jsonl"


def record(event: str, **payload) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "event": event, **payload}
    with STATE.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(row, flush=True)


def main() -> None:
    if EXTRAS_DONE.exists():
        record("extras_already_done")
        return
    record("waiting_for_formal_main")
    while not MAIN_DONE.exists():
        time.sleep(30)
    main_status = json.loads(MAIN_DONE.read_text(encoding="utf-8"))
    if main_status.get("status") != "all_done":
        raise RuntimeError(f"Formal main completion marker is invalid: {main_status}")
    record("formal_main_done", marker=str(MAIN_DONE.relative_to(ROOT)))
    command = [PYTHON, "supplement_experiments_20260713/scripts/run_v6_formal_extras.py"]
    record("extras_start", command=command)
    code = subprocess.run(command, cwd=ROOT, check=False).returncode
    if code != 0:
        record("extras_failed", returncode=code)
        raise SystemExit(code)
    if not EXTRAS_DONE.exists():
        raise RuntimeError("Extras process exited without all_done.json")
    record("extras_done", marker=str(EXTRAS_DONE.relative_to(ROOT)))


if __name__ == "__main__":
    main()
