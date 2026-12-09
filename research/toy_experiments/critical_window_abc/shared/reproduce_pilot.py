"""Execute the original pilot in a separate output directory; compare all CSVs."""
import csv
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
original = root.parent / "trajectory_pilot"
sys.path.insert(0, str(original))
import pilot

if __name__ == "__main__":
    pilot.HERE = root / "results" / "pilot"
    pilot.HERE.mkdir(parents=True, exist_ok=True)
    pilot.main()
    for old in sorted(original.glob("*.csv")):
        with old.open(newline="") as a, (pilot.HERE / old.name).open(newline="") as b:
            left, right = list(csv.reader(a)), list(csv.reader(b))
        assert len(left) == len(right), old
        for x, y in zip(left, right, strict=True):
            for u, v in zip(x, y, strict=True):
                if u != v:
                    assert abs(float(u) - float(v)) < 1e-10, (old, u, v)
        print("Verified", old.name, len(left) - 1, "rows")
