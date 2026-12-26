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
    run("matched/test_ablation.py")
    run("matched/test_successor.py")
    run("matched/analyze_successor.py")
    archive = ROOT / "matched" / "six_arm_report"
    rebuilt = ROOT / "matched" / "recheck" / "six_arm"
    reports = ["summary", "measurements", "paired", "changes", "episodes", "failures", "successor_fits"]
    for name in reports:
        if read_csv(archive / (name + ".csv")) != read_csv(rebuilt / (name + ".csv")):
            sys.exit(f"Six-arm replay disagrees with the archived {name} table")
    print("Six arms verified. All seven CSV tables match the archive.")


if __name__ == "__main__":
    main()
