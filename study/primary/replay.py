"""Check the two locked primary contrasts without executing model code or loading weights."""

from pathlib import Path
import hashlib, json, re, sys, tempfile, zipfile

ROOT = Path(__file__).resolve().parent
R = ROOT.parent / "registration"
E = ROOT.parent / "evaluation"
sys.path.insert(0, str(R))
from primary import run


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify():
    assert __debug__
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        arc = ROOT / "agreed_primary.zip"
        assert digest(arc) == "6f0b2ac0b4df494437d6dea18d098f84d63bde8bb715a83230d7faa3c11efb0b"
        with zipfile.ZipFile(arc) as z:
            names = z.namelist()
            assert len(names) == len(set(names)) == 181
            assert sum(i.file_size for i in z.infolist()) < 100_000_000
            assert all(
                n == "primary.json"
                or re.fullmatch(
                    r"trial/common/(bridge|uk)/[0-4]_[0-2]_(union|direct|union_shuffle)[.](npz|json)",
                    n,
                )
                for n in names
            )
            z.extractall(base)
        assert (base / "primary.json").read_bytes() == (ROOT / "primary.json").read_bytes()
        ans = run(base / "trial", R, E / "scoring.json", base / "primary.json")
        assert ans["criterion"] and not ans["above_size_threshold"] and ans["usable"] == 10000
        print("Checked 90 scores. Statistical criterion met. Joint size criterion missed.")


if __name__ == "__main__":
    verify()
