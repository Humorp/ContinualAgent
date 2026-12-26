"""Run the public CPU checks from a clean checkout using only Python's standard library."""
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(*args):
    subprocess.run([sys.executable, "-B", *args], cwd=ROOT, check=True)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream))


def main():
    if sys.version_info < (3, 10) or not __debug__:
        sys.exit("Use Python 3.10+ with assertions enabled.")
    run("reproduce.py")
    run("-m", "unittest", "discover", "-s", "tests", "-v")
    run("matched/test_design.py")
    run("matched/analyze.py")
    expected = ROOT / "matched" / "trial" / "report"
    files = ["episodes.csv", "fits.csv", "measurements.csv", "paired_changes.csv", "summary.csv"]
    for name in files:
        if read_csv(expected / name) != read_csv(ROOT / "matched" / "recheck" / name):
            sys.exit(f"Archived and replayed tables differ in {name}")
    print("All five matched reports agree with the archived tables.")


if __name__ == "__main__":
    main()
