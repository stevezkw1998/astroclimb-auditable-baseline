"""Check the public commands against hand-computable examples."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import evaluate as ev

ROOT = Path(__file__).resolve().parent
EXAMPLES = ROOT / "examples"
SF, SP, RP, UP = ev.CLASSES


def cli(*args, check=True):
    return subprocess.run(
        [sys.executable, "-B", str(ROOT / "evaluate.py"), *map(str, args)],
        check=check,
        capture_output=True,
        text=True,
    )


class ScoringTests(unittest.TestCase):
    def test_missing_class_stays_in_denominator(self):
        self.assertEqual(ev.metrics([SP], [SP])["macro_f1"], 0.25)
        self.assertEqual(ev.metrics([UP], [SF])["macro_f1"], 0.0)

    def test_confusion_orientation_and_ties(self):
        report = ev.metrics([SP, SP, UP], [RP, RP, SP])
        self.assertEqual(report["confusion"][1], [0, 0, 2, 0])
        self.assertEqual(report["confusion"][2][1], 0)
        self.assertEqual(ev.winner([0.25] * 4), SF)
        self.assertEqual(ev.winner([0, 0.5, 0.5, 0]), SP)

    def test_bad_labels_and_lengths(self):
        for gold, pred in [([], []), ([SP], []), ([UP], ["other"]), (["other"], [SP])]:
            with self.subTest(gold=gold, pred=pred), self.assertRaises(ValueError):
                ev.metrics(gold, pred)

    def test_table_uses_published_aggregate(self):
        record = json.loads(cli("table").stdout)
        self.assertEqual(record["mode"], "published_aggregate_only")
        report = record["fusion"]
        self.assertEqual(report["n"], 2000)
        self.assertEqual(sum(report["predicted"].values()), 2000)
        self.assertAlmostEqual(report["macro_f1"], 0.6718983672504739)
        self.assertEqual(
            [round(report["per_class_f1"][c], 2) for c in ev.CLASSES],
            [0.80, 0.71, 0.37, 0.81],
        )

    def test_id_join_matches_synthetic_fusion(self):
        scores = json.loads(
            cli("score", EXAMPLES / "gold.jsonl", EXAMPLES / "predictions.jsonl").stdout
        )
        path = EXAMPLES / "synthetic.jsonl"
        report = json.loads(cli("views", path).stdout)
        self.assertEqual(
            report["input_sha256"], hashlib.sha256(path.read_bytes()).hexdigest()
        )
        self.assertEqual(report["scores"]["fused"], scores["score"])
        self.assertAlmostEqual(scores["score"]["macro_f1"], 17 / 24)
        self.assertEqual(report["n"], 6)
        self.assertEqual(report["fallback_pairs"], 1)
        self.assertEqual(report["complete_pairs"], 5)
        self.assertEqual(report["coverage"], 5 / 6)
        self.assertIsNone(report["scores"]["luna"])
        self.assertEqual(report["scores"]["m7_raw"]["macro_f1"], 0.25)

    def test_correct_coverage_for_all_success_and_all_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.jsonl"
            for view, complete in [
                ([10, 25, 50, 15], True),
                (None, False),
                ([10, 15], False),
            ]:
                item = {
                    "id": "x",
                    "target": RP,
                    "pair_type": "II",
                    "m7": [0.6, 0.12, 0.24, 0.04],
                    "views": [view] * 6,
                }
                path.write_text(json.dumps(item), encoding="utf-8")
                report = ev.score_views(path)
                self.assertEqual(report["coverage"], float(complete))
                self.assertEqual(report["scores"]["luna"] is not None, complete)
                self.assertEqual(report["scores"]["fused"]["macro_f1"], 0.25)
                self.assertEqual(report["scores"]["m7_raw"]["macro_f1"], 0)
                if not complete:
                    self.assertEqual(
                        report["scores"]["m7_masked"], report["scores"]["fused"]
                    )

    def test_fail_closed_without_echoing_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.jsonl"
            good = '{"id":"sensitive-id","target":"same_paper"}'
            for content in (
                "",
                "\n",
                good,
                good + "\n" + good,
                good.replace("sensitive-id", " "),
                good[:-1] + ',"id":"b"}',
                good[:-1] + ',"extra":1}',
                good.replace('"same_paper"', "NaN"),
            ):
                path.write_text(content, encoding="utf-8")
                result = cli("score", path, EXAMPLES / "predictions.jsonl", check=False)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(result.stdout)
                self.assertNotIn("sensitive-id", result.stderr)
                self.assertNotIn("Traceback", result.stderr)

    def test_duplicate_json_keys_and_nonfinite_values_are_rejected_at_parse(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.jsonl"
            for text in (
                '{"id":"a","id":"a","target":"same_paper"}',
                '{"id":"a","target":Infinity}',
            ):
                path.write_text(text, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "invalid JSON"):
                    ev.score_files(path, EXAMPLES / "predictions.jsonl")

    def test_impossible_reference_is_rejected_even_on_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.jsonl"
            for pair_type in ("II", "TT"):
                item = {
                    "id": "toy",
                    "target": SF,
                    "pair_type": pair_type,
                    "m7": [0.25] * 4,
                    "views": [None] * 6,
                }
                path.write_text(json.dumps(item), encoding="utf-8")
                with (
                    self.subTest(pair_type=pair_type),
                    self.assertRaisesRegex(ValueError, "inconsistent same_figure"),
                ):
                    ev.score_views(path)

    def test_wrong_ids_even_when_lengths_match(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "guesses.jsonl"
            text = (EXAMPLES / "predictions.jsonl").read_text(encoding="utf-8")
            path.write_text(text.replace("toy-1", "new-id"), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "ID sets"):
                ev.score_files(EXAMPLES / "gold.jsonl", path)


if __name__ == "__main__":
    unittest.main()
