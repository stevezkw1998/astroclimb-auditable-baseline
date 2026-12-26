"""A small offline relationship classifier for a local, labeled pair CSV."""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import re
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from evaluate import CLASSES, metrics

HEADER = ["id", *CLASSES, "obj_1", "obj_2"]
SEED = "astroclimb-baseline-v1"
MAX_FIELD = 32 * 1024 * 1024
TOKEN = re.compile(r"[A-Za-z0-9]+")


@dataclass(frozen=True)
class Row:
    ident: str
    label: str
    digest_1: str
    digest_2: str
    modality: str
    feature_bin: int


def _endpoint(value: str):
    """Read only PNG header geometry. Never decompress image pixels."""
    if not value.startswith("iVBORw0KGgo"):
        return hashlib.sha256(value.encode("utf-8")).hexdigest(), None
    try:
        raw = base64.b64decode(value, validate=True)
    except (ValueError, TypeError):
        raise ValueError("invalid base64 endpoint") from None
    header = b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR"
    if len(raw) < 33 or not raw.startswith(header):
        raise ValueError("invalid PNG header")
    width = int.from_bytes(raw[16:20], "big")
    height = int.from_bytes(raw[20:24], "big")
    if not (0 < width < 2**31 and 0 < height < 2**31):
        raise ValueError("invalid PNG dimensions")
    return hashlib.sha256(raw).hexdigest(), (width, height)


def _features(a, b, sa, sb):
    if sa and sb:
        areas = [w * h for w, h in (sa, sb)]
        aspects = [w / h for w, h in (sa, sb)]
        similarity = (min(areas) / max(areas) + min(aspects) / max(aspects)) / 2
        return "II", min(4, int(5 * similarity))
    if sa or sb:
        return "IT", 0
    left, right = (set(TOKEN.findall(text.lower())) for text in (a, b))
    union = left | right
    overlap = len(left & right) / len(union) if union else 0.0
    return "TT", min(4, int(5 * overlap))


class _HashReader(io.RawIOBase):
    """Hash the same bytes the CSV parser reads, including original newlines."""

    def __init__(self, source):
        super().__init__()
        self.source = source
        self.digest = hashlib.sha256()

    def readable(self):
        return True

    def readinto(self, buffer):
        n = self.source.readinto(buffer)
        if n:
            self.digest.update(memoryview(buffer)[:n])
        return n


def _parse(reader):
    if next(reader, None) != HEADER:
        raise ValueError("invalid CSV header")
    rows, ids, pairs = [], set(), set()
    for row_number, values in enumerate(reader, 2):
        if len(values) != len(HEADER) or not all(v.strip() for v in values):
            raise ValueError(f"invalid CSV record {row_number}")
        ident, bits = values[0], values[1:5]
        if ident in ids:
            raise ValueError(f"duplicate ID in record {row_number}")
        ids.add(ident)
        if not set(bits) <= {"0", "1"} or bits.count("1") != 1:
            raise ValueError(f"invalid one-hot label in record {row_number}")
        a, b = values[5:]
        d1, sa = _endpoint(a)
        d2, sb = _endpoint(b)
        pair = tuple(sorted((d1, d2)))
        if pair in pairs:
            raise ValueError(f"duplicate unordered pair in record {row_number}")
        pairs.add(pair)
        modality, feature_bin = _features(a, b, sa, sb)
        label = CLASSES[bits.index("1")]
        if modality != "IT" and label == "same_figure":
            raise ValueError(f"inconsistent same_figure label in record {row_number}")
        rows.append(Row(ident, label, d1, d2, modality, feature_bin))
    if not rows:
        raise ValueError("empty CSV")
    return rows


def load_rows(path: str | Path):
    """Stream a labeled training CSV and retain only compact row summaries."""
    path = Path(path)
    if any(
        word in path.name.lower() for word in ("test", "solution", "sample_submission")
    ):
        raise ValueError("disallowed input filename")
    previous = csv.field_size_limit(MAX_FIELD)
    try:
        with path.open("rb") as raw:
            source = _HashReader(raw)
            with io.TextIOWrapper(
                io.BufferedReader(source), encoding="utf-8", newline=""
            ) as stream:
                rows = _parse(csv.reader(stream, strict=True))
            return rows, source.digest.hexdigest()
    except (csv.Error, UnicodeDecodeError):
        raise ValueError("invalid UTF-8 CSV or field exceeds the size limit") from None
    finally:
        csv.field_size_limit(previous)


def _roots(rows):
    """Find a stable representative for each component, regardless of edge order."""
    parent = {}

    def root(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for row in rows:
        a, b = root(row.digest_1), root(row.digest_2)
        parent[max(a, b)] = min(a, b)
    return {endpoint: root(endpoint) for endpoint in parent}


def split_rows(rows: Sequence[Row], seed=SEED):
    roots = _roots(rows)
    components = sorted(set(roots.values()))
    if len(components) < 2:
        raise ValueError("need at least two connected components")

    def assigned(component):
        digest = hashlib.sha256((seed + "|" + component).encode()).digest()
        return int.from_bytes(digest, "big") * 5 < 2**256

    chosen = {c for c in components if assigned(c)}
    if not chosen:
        chosen.add(components[-1])
    if len(chosen) == len(components):
        chosen.remove(components[0])
    train, val = [], []
    for row in rows:
        partition = val if roots[row.digest_1] in chosen else train
        partition.append(row)
    return train, val, components


def predict(train: Sequence[Row], examples: Sequence[Row]):
    """Take the most common feasible training label in each feature bin."""
    counts = Counter((r.modality, r.feature_bin, r.label) for r in train)
    result = []
    for row in examples:
        allowed = CLASSES if row.modality == "IT" else CLASSES[1:]
        # Equal add-one smoothing leaves this argmax unchanged.
        result.append(
            max(allowed, key=lambda c: counts[row.modality, row.feature_bin, c])
        )
    return result


def run(path: str | Path, seed=SEED):
    rows, file_hash = load_rows(path)
    train, val, components = split_rows(rows, seed)
    train_endpoints = {d for r in train for d in (r.digest_1, r.digest_2)}
    val_endpoints = {d for r in val for d in (r.digest_1, r.digest_2)}
    if train_endpoints & val_endpoints:
        raise ValueError("endpoint overlap across partitions")
    return {
        "input_sha256": file_hash,
        "seed": seed,
        "classes": CLASSES,
        "train_rows": len(train),
        "val_rows": len(val),
        "components": len(components),
        "train_components": len(train_endpoints.intersection(components)),
        "val_components": len(val_endpoints.intersection(components)),
        "cross_overlap": len(train_endpoints & val_endpoints),
        "score": metrics((r.label for r in val), predict(train, val)),
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python3 baseline.py /path/to/train.csv")
    try:
        print(json.dumps(run(sys.argv[1]), indent=2))
    except OSError:
        raise SystemExit("could not read input file") from None
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
