"""Rebuild the concrete performance decision and case selections on CPU.
Python 3.11+ with NumPy. Does not load models or photographs. Keep assertions enabled.
"""

from pathlib import Path
import csv, hashlib, json, math, os, re, shutil, subprocess, sys, tempfile, zipfile

HOME = Path(__file__).resolve().parent
STUDY = HOME.parent
LOCK = "c12b762b4c357a3e3fa8ceb68eeb7e24ad352a458c7f2f38a9bdb28adb522993"
COHORT = "a46486bcdde6897c26110b64d1eb975082e4978e4d2dfe9593e02691ea07e61e"
ARCHIVE = "5e9186a084b3b43deab4abe584f24cef9613f9087f710b691889a44b0efd485b"


def sha(f):
    with f.open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            compare(a[k], b[k])
    elif isinstance(a, list):
        for u, v in zip(a, b, strict=True):
            compare(u, v)
    elif isinstance(a, bool) or a is None:
        assert a is b
    elif isinstance(a, (float, int)):
        assert math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-12), (a, b)
    elif isinstance(a, str) and a != b:
        assert isinstance(b, str)
        if max(len(a), len(b)) > 32:
            raise AssertionError((a, b))
        compare(float(a), float(b))
    else:
        assert a == b


def run():
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    pack = HOME / "concrete_scores.zip"
    inputs = STUDY / "follow_inputs"
    assert sha(pack) == ARCHIVE
    assert sha(STUDY / "one_view/one_lock.json") == LOCK
    assert sha(inputs / "roster.json") == COHORT
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for f in [
            "one_lock.json",
            "one_states.json",
            "one_result.py",
            "one_support.py",
            "field_values.py",
            "paired_history.py",
            "group_summary.py",
            "one_identity.py",
        ]:
            shutil.copyfile(STUDY / "one_view" / f, root / f)
        for k in [
            "registration/models.json",
            "registration/native_scores.py",
            "evaluation/scoring.json",
        ]:
            shutil.copyfile(STUDY / k, root / Path(k).name)
        target = {
            "testing_one/" + scope + "/concrete/" + str(i) + "_" + str(j) + "_" + arm + "." + ext
            for i in range(5)
            for j in range(3)
            for scope, arm in (
                ("single", "one_conf"),
                ("single", "one_direct"),
                ("common", "union"),
            )
            for ext in ("npz", "json")
        }
        with zipfile.ZipFile(pack) as z:
            assert len(z.namelist()) == 90 and set(z.namelist()) == target
            assert sum(t.file_size for t in z.infolist()) < 40_000_000
            z.extractall(root)
        for script, folder, mode, extra in [
            ("one_result.py", "analysis", ["decision"], []),
            ("one_support.py", "more", [], ["concrete"]),
        ]:
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    script,
                    "testing_one",
                    str(inputs),
                    folder,
                    *mode,
                    LOCK,
                    COHORT,
                    *extra,
                ],
                check=True,
                cwd=root,
            )
        n = 0
        for folder in ["analysis", "more"]:
            wanted = HOME / folder
            here = root / folder
            assert {p.name for p in wanted.iterdir()} == {p.name for p in here.iterdir()}
            for p in wanted.iterdir():
                result = here / p.name
                if p.suffix == ".json":
                    compare(json.loads(p.read_bytes()), json.loads(result.read_bytes()))
                else:
                    assert p.suffix == ".csv"
                    with (
                        p.open(encoding="utf8", newline="") as h,
                        result.open(encoding="utf8", newline="") as k,
                    ):
                        compare(list(csv.reader(h)), list(csv.reader(k)))
                n += 1
        print(
            "Checked 45 score sets and", n, "derived files including decision and case selection."
        )


if __name__ == "__main__":
    run()
