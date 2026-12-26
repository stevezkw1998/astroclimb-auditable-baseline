"""Offline four-class scoring, six-view aggregation and a published-count check."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from pool import combine

CLASSES = ("same_figure", "same_paper", "related_papers", "unrelated_papers")


def _summary(support, predicted, correct):
    f1 = {}
    for label, n, guesses, hits in zip(CLASSES, support, predicted, correct):
        f1[label] = 2 * hits / (n + guesses) if n + guesses else 0.0
    return {
        "n": sum(support),
        "support": dict(zip(CLASSES, support)),
        "predicted": dict(zip(CLASSES, predicted)),
        "per_class_f1": f1,
        "macro_f1": math.fsum(f1.values()) / len(CLASSES),
    }


def metrics(gold: Iterable[str], predictions: Iterable[str]) -> dict:
    """Score aligned, nonempty inputs. Rows are gold and columns are predictions."""
    gold, predictions = list(gold), list(predictions)
    if not gold or len(gold) != len(predictions):
        raise ValueError("expected equal nonzero label counts")
    if any(value not in CLASSES for column in (gold, predictions) for value in column):
        raise ValueError("unknown class label")
    counts = Counter(zip(gold, predictions))
    matrix = [[counts[g, p] for p in CLASSES] for g in CLASSES]
    result = _summary(
        list(map(sum, matrix)),
        list(map(sum, zip(*matrix))),
        [counts[c, c] for c in CLASSES],
    )
    result["confusion"] = matrix
    return result


def table_check() -> dict:
    """Recalculate fusion F1 from margins and diagonal derived from public Table 2."""
    return {
        "mode": "published_aggregate_only",
        "source": "https://aclanthology.org/2026.wasp-1.5.pdf#page=3",
        "classes": CLASSES,
        "fusion": _summary(
            [200, 600, 600, 600], [302, 775, 175, 748], [200, 489, 142, 548]
        ),
    }


def winner(probabilities) -> str:
    """Resolve equal maxima in the fixed class order."""
    return CLASSES[max(range(len(CLASSES)), key=probabilities.__getitem__)]


def _unique_object(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate JSON field")
    return obj


def _reject_constant(_):
    raise ValueError("non-finite JSON constant")


def _read(path: Path, fields: set) -> tuple:
    digest = hashlib.sha256()
    records = {}
    with path.open("rb") as stream:
        for line_number, line in enumerate(stream, 1):
            digest.update(line)
            try:
                record = json.loads(
                    line.decode("utf-8"),
                    object_pairs_hook=_unique_object,
                    parse_constant=_reject_constant,
                )
            except (ValueError, RecursionError):
                raise ValueError(f"invalid JSON on line {line_number}") from None
            if not isinstance(record, dict) or set(record) != fields:
                raise ValueError(f"wrong fields on line {line_number}")
            key = record["id"]
            if not isinstance(key, str) or not key.strip() or key in records:
                raise ValueError(f"missing or duplicate ID on line {line_number}")
            records[key] = record
    if not records:
        raise ValueError("empty input")
    return records, digest.hexdigest()


def score_files(gold_path: Path, prediction_path: Path) -> dict:
    """Score one prediction per reference ID. File order can differ."""
    references, gold_hash = _read(gold_path, {"id", "target"})
    guesses, pred_hash = _read(prediction_path, {"id", "prediction"})
    if references.keys() != guesses.keys():
        raise ValueError("gold and prediction ID sets differ")
    return {
        "mode": "aligned_labels",
        "classes": CLASSES,
        "gold_sha256": gold_hash,
        "predictions_sha256": pred_hash,
        "score": metrics(
            (r["target"] for r in references.values()),
            (guesses[key]["prediction"] for key in references),
        ),
    }


def score_views(path: Path) -> dict:
    records, digest = _read(path, {"id", "target", "pair_type", "m7", "views"})
    gold = []
    labels = {key: [] for key in ("m7_raw", "m7_masked", "luna", "fused")}
    for number, row in enumerate(records.values(), 1):
        if row["target"] == "same_figure" and row["pair_type"] in ("II", "TT"):
            raise ValueError(f"inconsistent same_figure label on line {number}")
        gold.append(row["target"])
        try:
            combined = combine(row["m7"], row["views"], row["pair_type"])
        except (ValueError, OverflowError) as exc:
            raise ValueError(
                f"invalid aggregation input on line {number}: {exc}"
            ) from None
        for name, preds in labels.items():
            if combined[name] is not None:
                preds.append(winner(combined[name]))
    covered = len(labels["luna"])
    # A score on the successful subset would silently change the denominator.
    return {
        "mode": "six_views",
        "classes": CLASSES,
        "input_sha256": digest,
        "n": len(gold),
        "complete_pairs": covered,
        "fallback_pairs": len(gold) - covered,
        "coverage": covered / len(gold),
        "scores": {
            name: metrics(gold, pred) if len(pred) == len(gold) else None
            for name, pred in labels.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("table", help="check published aggregate fusion F1")
    score = modes.add_parser("score", help="join two JSONL files by ID")
    score.add_argument("gold", type=Path)
    score.add_argument("predictions", type=Path)
    views = modes.add_parser("views", help="pool and score six-view JSONL")
    views.add_argument("input", type=Path)
    args = parser.parse_args()
    try:
        if args.mode == "score":
            result = score_files(args.gold, args.predictions)
        elif args.mode == "views":
            result = score_views(args.input)
        else:
            result = table_check()
    except OSError:
        parser.error("could not read input file")
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
