"""CPU integration tests using synthetic histories and temporary outputs."""

import csv
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import run


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def invoke(*args):
    with patch.object(sys, "argv", ["run.py", *args]):
        run.main()


class ExperimentTests(unittest.TestCase):
    def test_paper_suites(self):
        for suite, expected in (("six", 6), ("deterministic", 2)):
            with self.subTest(suite=suite), TemporaryDirectory() as tmp:
                root = Path(tmp)
                args = ["--suite", suite, "--smoke", "--output-root", tmp]
                invoke(*args)
                runs = read_csv(root / "all_runs.csv")
                summary = read_csv(root / "main_comparison.csv")
                curves = read_csv(root / "training_curves.csv")
                for records in (runs, summary, curves):
                    self.assertEqual(len(records), expected)
                    self.assertEqual({r["method"] for r in records}, set(run.SUITES[suite]))
                for filename in ("all_runs.csv", "training_curves.csv"):
                    actual = read_csv(root / filename)[0]
                    paper = read_csv(run.ROOT / "results" / filename)[0]
                    self.assertEqual(list(actual), list(paper))
                for row, stats, curve in zip(runs, summary, curves):
                    self.assertEqual(row["partial"], "True")
                    self.assertEqual(stats["n"], "1")
                    self.assertEqual(stats["mse_mean"], row["mse"])
                    self.assertEqual(stats["mae_mean"], row["mae"])
                    for key in ("suite", "dataset", "seed", "method"):
                        self.assertEqual(curve[key], row[key])
                    log = root / "synthetic_seed2025" / row["method"] / "training_log.json"
                    record = json.loads(log.read_text(encoding="utf-8"))[0]
                    for key, value in record.items():
                        self.assertEqual(float(curve[key]), value)

                tables = {p: p.read_bytes() for p in root.glob("*.csv") if p.name != "synthetic.csv"}
                for path in tables:
                    path.unlink()
                invoke("aggregate", "--output-root", tmp)
                for path, contents in tables.items():
                    self.assertEqual(path.read_bytes(), contents)

                # A damaged log must not replace any previously verified table.
                log.write_text("[]", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "checksum"):
                    invoke("aggregate", "--output-root", tmp)
                for path, contents in tables.items():
                    self.assertEqual(path.read_bytes(), contents)


if __name__ == "__main__":
    unittest.main()
