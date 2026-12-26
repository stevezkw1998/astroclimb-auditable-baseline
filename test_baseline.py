import base64
import csv
import hashlib
import io
import json
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

import baseline


def png_data(width=1, height=1):
    """Return a tiny valid RGBA PNG made without third-party packages."""

    def chunk(kind, payload):
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
        )

    raw = (b"\x00" + b"\xff\x00\x00\xff" * width) * height
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def csv_bytes(rows, *, line_terminator="\r\n"):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator=line_terminator)
    writer.writerow(baseline.HEADER)
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def write_csv(path, rows, **kwargs):
    path.write_bytes(csv_bytes(rows, **kwargs))


class BaselineTests(unittest.TestCase):
    def test_load_rows_hashes_exact_crlf_bytes_and_quoted_newline(self):
        rows = [["a", 0, 1, 0, 0, "alpha", "line one\nline two"]]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.csv"
            payload = csv_bytes(rows)
            path.write_bytes(payload)
            loaded, digest = baseline.load_rows(path)
        self.assertEqual(digest, hashlib.sha256(payload).hexdigest())
        self.assertEqual(loaded[0].ident, "a")
        self.assertEqual(len(loaded), 1)

    def test_split_is_deterministic_for_reversal_and_endpoint_swaps(self):
        rows = [
            ["a", 0, 1, 0, 0, "node-a", "node-b"],
            ["b", 0, 1, 0, 0, "node-b", "node-c"],
            ["c", 0, 0, 1, 0, "node-d", "node-e"],
            ["d", 0, 0, 0, 1, "node-e", "node-f"],
            ["e", 0, 1, 0, 0, "node-g", "node-h"],
            ["f", 0, 0, 1, 0, "node-i", "node-j"],
        ]
        swapped = [row[:5] + [row[6], row[5]] for row in rows]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [
                root / name for name in ("forward.csv", "reversed.csv", "swapped.csv")
            ]
            write_csv(paths[0], rows)
            write_csv(paths[1], list(reversed(rows)))
            write_csv(paths[2], swapped)
            splits = []
            for path in paths:
                loaded, _ = baseline.load_rows(path)
                train, validation, components = baseline.split_rows(loaded)
                splits.append(
                    (
                        {row.ident for row in train},
                        {row.ident for row in validation},
                        tuple(components),
                        train,
                        validation,
                    )
                )
        self.assertEqual(splits[0][:3], splits[1][:3])
        self.assertEqual(splits[0][:3], splits[2][:3])
        train, validation = splits[0][3:]
        train_objects = {
            digest for row in train for digest in (row.digest_1, row.digest_2)
        }
        validation_objects = {
            digest for row in validation for digest in (row.digest_1, row.digest_2)
        }
        self.assertTrue(train and validation)
        self.assertTrue(train_objects.isdisjoint(validation_objects))

    def test_cli_emits_json_report_without_stubbing(self):
        rows = [
            [
                str(i),
                0,
                1 if i % 2 == 0 else 0,
                0,
                1 if i % 2 else 0,
                f"object-{i}-a",
                f"object-{i}-b",
            ]
            for i in range(10)
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.csv"
            write_csv(path, rows)
            expected_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            result = subprocess.run(
                [sys.executable, "-B", str(Path(baseline.__file__)), str(path)],
                cwd=Path(baseline.__file__).parent,
                capture_output=True,
                text=True,
                check=True,
            )
        report = json.loads(result.stdout)
        self.assertEqual(report["input_sha256"], expected_hash)
        self.assertGreater(report["train_rows"], 0)
        self.assertGreater(report["val_rows"], 0)
        self.assertEqual(report["cross_overlap"], 0)
        self.assertEqual(report["score"]["n"], report["val_rows"])
        self.assertIn("macro_f1", report["score"])

    def test_rejects_malformed_rows_duplicate_ids_and_pairs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cases = [
                [["a", 0, 1, 0, 0, "x", "y"], ["a", 0, 1, 0, 0, "u", "v"]],
                [["a", 0, 1, 0, 0, "x", "y"], ["b", 0, 1, 0, 0, "y", "x"]],
                [["a", 0, 1, 1, 0, "x", "y"]],
                [["a", 0, 1, 0, 0, "x", ""]],
            ]
            for number, rows in enumerate(cases):
                path = root / f"malformed-{number}.csv"
                write_csv(path, rows)
                with self.subTest(number=number), self.assertRaises(ValueError):
                    baseline.load_rows(path)

    def test_rejects_disallowed_filenames(self):
        rows = [["a", 0, 1, 0, 0, "x", "y"]]
        with tempfile.TemporaryDirectory() as directory:
            for name in ("solution.csv", "sample_submission.csv", "test.csv"):
                path = Path(directory) / name
                write_csv(path, rows)
                with self.subTest(name=name), self.assertRaises(ValueError):
                    baseline.load_rows(path)

    def test_accepts_tiny_png_and_rejects_bad_ihdr_or_zero_size(self):
        good = base64.b64encode(png_data()).decode("ascii")
        bad_ihdr = base64.b64encode(
            b"\x89PNG\r\n\x1a\n" + b"\x00" * 4 + b"x" * 21
        ).decode("ascii")
        zero_size = base64.b64encode(png_data(0, 1)).decode("ascii")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_csv(
                root / "good.csv",
                [["a", 0, 1, 0, 0, good, good], ["b", 1, 0, 0, 0, "panel", good]],
            )
            loaded, _ = baseline.load_rows(root / "good.csv")
            self.assertEqual(loaded[0].modality, "II")
            self.assertEqual(loaded[1].modality, "IT")
            for name, endpoint in (("bad.csv", bad_ihdr), ("zero.csv", zero_size)):
                write_csv(root / name, [["a", 0, 1, 0, 0, endpoint, endpoint]])
                with self.subTest(name=name), self.assertRaises(ValueError):
                    baseline.load_rows(root / name)

    def test_only_training_labels_count_and_ties_respect_feasible_classes(self):
        def row(key, label, modality):
            return baseline.Row(key, label, "a", "b", modality, 0)

        train = [row("a", "unrelated_papers", "TT"), row("b", "related_papers", "TT")]
        cases = [
            row("c", "same_paper", "TT"),
            row("d", "same_paper", "IT"),
            row("e", "related_papers", "II"),
        ]
        self.assertEqual(
            baseline.predict(train, cases),
            ["related_papers", "same_figure", "same_paper"],
        )
        changed = [row(r.ident, "unrelated_papers", r.modality) for r in cases]
        self.assertEqual(
            baseline.predict(train, changed), baseline.predict(train, cases)
        )


if __name__ == "__main__":
    unittest.main()
