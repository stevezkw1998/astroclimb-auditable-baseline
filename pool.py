"""Deterministic aggregation used by the public AstroCLIMB baseline.

The implementation deliberately has no dependencies beyond the Python standard
library.  Categories are ordered SF, SP, RP, UP throughout this module.
"""

from __future__ import annotations

import math
from typing import Any

_CATEGORIES = 4
_VIEW_COUNT = 6
_MASKED_PAIRS = {"II", "TT"}
_TOLERANCE = 1e-8
_EPSILON = 1e-9


def _validate_m7(m7: Any) -> list[float]:
    if not isinstance(m7, list) or len(m7) != _CATEGORIES:
        raise ValueError("m7 must be a list of four numbers")
    if any(type(x) not in (int, float) or not 0 <= x <= 1 for x in m7):
        raise ValueError("m7 entries must be numbers in [0, 1]")
    values = [float(x) for x in m7]
    total = math.fsum(values)
    if abs(total - 1.0) > _TOLERANCE:
        raise ValueError("m7 must sum to one")
    return [value / total for value in values]


def _mask(values: list[float]) -> list[float]:
    masked = list(values)
    masked[0] = 0.0
    total = math.fsum(masked)
    if total <= 0.0:
        raise ValueError("SF masking leaves no probability mass")
    return [value / total for value in masked]


def _valid_view(view: Any) -> bool:
    if not isinstance(view, list) or len(view) != _CATEGORIES:
        return False
    if any(isinstance(value, bool) or not isinstance(value, int) for value in view):
        return False
    return all(0 <= value <= 100 for value in view) and sum(view) == 100


def _pool_views(views: list[Any]) -> list[float] | None:
    if not isinstance(views, list) or len(views) != _VIEW_COUNT:
        raise ValueError("views must contain exactly six slots")
    if any(view is None or not _valid_view(view) for view in views):
        return None

    # Work in log space so that the geometric product remains stable, while
    # retaining the specified floor for zero-percentage entries.
    pooled = []
    for index in range(_CATEGORIES):
        log_mean = (
            math.fsum(math.log(max(view[index], _EPSILON) / 100.0) for view in views)
            / _VIEW_COUNT
        )
        pooled.append(math.exp(log_mean))
    total = math.fsum(pooled)
    return [value / total for value in pooled]


def combine(m7: list, views: list, pair_type: str) -> dict[str, Any]:
    """Combine normalized M7 probabilities with six percentage views.

    Invalid M7 or pair metadata is a caller error and raises ``ValueError``.
    A failed or malformed view causes the documented masked-M7 fallback.
    """

    raw = _validate_m7(m7)
    if not isinstance(pair_type, str) or pair_type not in {"II", "IT", "TT"}:
        raise ValueError("pair_type must be 'II', 'IT', or 'TT'")

    masked_m7 = _mask(raw) if pair_type in _MASKED_PAIRS else list(raw)
    pooled = _pool_views(views)
    if pooled is None:
        return {
            "m7_raw": list(raw),
            "m7_masked": masked_m7,
            "luna": None,
            "fused": list(masked_m7),
            "fallback": True,
        }

    fusion_luna = _mask(pooled) if pair_type in _MASKED_PAIRS else pooled
    fused = [(left + right) / 2.0 for left, right in zip(masked_m7, fusion_luna)]
    return {
        "m7_raw": list(raw),
        "m7_masked": masked_m7,
        "luna": fusion_luna,
        "fused": fused,
        "fallback": False,
    }
