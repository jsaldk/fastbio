"""Score FastBio tool records after independent human review.

The reviewer must reproduce the PR and confirm the pinned baseline, fixture,
device, software, flags and warm/cold timing protocol match in every pair.
Check the full output, order, discrete decisions and exit status, including
edge cases. For Pareto, approve one continuous field and its scale in advance.
Check that all other bytes match and that error is the largest absolute field
difference divided by that fixed scale across all cases. These properties are
reviewer attestations. This module checks the records and computes scores.

Each reviewed JSON record has the following fields.

  id            Published tool ID.
  lane          "exact" or "pareto".
  by, pr        GitHub handle without @ and positive FastBio PR number.
  date, result  YYYY-MM-DD review date and a short public finding.
  benchmark     Stable description of the operation, fixture, device, software,
                flags and cold/warm protocol. Reuse it verbatim for comparisons.
  base          Full 40-digit hexadecimal FastBio reference commit.
  times         At least seven [baseline_seconds, candidate_seconds] pairs.
  identical     Boolean, true only if all output bytes matched.
  invariants    Boolean, true after verifying all required invariants.
  field, scale  For Pareto, the field name with units and positive fixed scale.
                For exact, use an empty string and zero.
  error         Maximum absolute normalized error. Use zero for exact.

Do not submit speed or frontier. Both are derived by score().
"""
from collections import defaultdict
from datetime import date
from fractions import Fraction
import math
import re
from statistics import median


_FIELDS = frozenset("id lane by pr date result benchmark base times error "
                    "identical invariants field scale".split())


def _finite(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _speed(times):
    if not isinstance(times, list) or len(times) < 7:
        raise ValueError("need at least seven paired wall times")
    ratios = []
    for pair in times:
        if (not isinstance(pair, list) or len(pair) != 2 or
                not all(_finite(t) and t > 0 for t in pair)):
            raise ValueError("each pair needs positive finite baseline and candidate seconds")
        # Preserve decimal boundaries, e.g. 0.11 / 0.10 is exactly 1.10.
        ratios.append(Fraction(str(pair[0])) / Fraction(str(pair[1])))
    if 7 * sum(r > 1 for r in ratios) < 6 * len(ratios):
        raise ValueError("fewer than six sevenths of the pairs improved")
    return median(ratios)


def _validate(tool_ids, row):
    if not isinstance(row, dict) or row.keys() != _FIELDS:
        raise ValueError("unexpected or missing record fields")
    for key in ("id", "by", "date", "result", "benchmark", "base", "lane"):
        if not isinstance(row[key], str) or not row[key].strip():
            raise ValueError(f"{key} must be nonempty text")
    if row["id"] not in tool_ids or row["lane"] not in ("exact", "pareto"):
        raise ValueError("unknown tool or lane")
    if not re.fullmatch(r"[a-zA-Z0-9-]{1,39}", row["by"]):
        raise ValueError("expected a GitHub handle without @")
    if type(row["pr"]) is not int or row["pr"] < 1:
        raise ValueError("expected a positive PR number")
    if date.fromisoformat(row["date"]).isoformat() != row["date"]:
        raise ValueError("expected a YYYY-MM-DD review date")
    if not re.fullmatch(r"[0-9a-fA-F]{40}", row["base"]):
        raise ValueError("expected a full FastBio baseline commit")
    if row["invariants"] is not True:
        raise ValueError("all invariants must pass")
    if not _finite(row["error"]) or not _finite(row["scale"]) or row["scale"] < 0:
        raise ValueError("expected finite error and nonnegative finite scale")
    if not isinstance(row["field"], str):
        raise ValueError("field must be text")
    speed = _speed(row["times"])
    if row["lane"] == "exact":
        if row["identical"] is not True or row["error"] != 0 or row["field"]:
            raise ValueError("exact requires identical bytes and zero error")
        if speed < Fraction("1.10"):
            raise ValueError("exact requires at least 1.10x")
    else:
        if row["identical"] is not False or not 0 < row["error"] <= 1e-6:
            raise ValueError("Pareto requires changed bytes and error in (0, 1e-6]")
        if not row["field"].strip() or row["scale"] <= 0:
            raise ValueError("Pareto requires a named continuous field and positive scale")
        if speed < Fraction("1.50"):
            raise ValueError("Pareto requires at least 1.50x")
    try:
        return float(speed)
    except OverflowError:
        raise ValueError("nonfinite speedup") from None


def score(tool_ids: set, records: list) -> list:
    """Validate all records or raise ValueError. Return new rows, newest first."""
    if not isinstance(records, list):
        raise ValueError("tool records must be a list")
    groups = defaultdict(list)
    definitions = {}
    seen = set()
    rows = []
    for index, record in enumerate(records):
        try:
            speed = _validate(tool_ids, record)
            if record["pr"] in seen:
                raise ValueError("duplicate PR")
            seen.add(record["pr"])
            key = (record["id"], record["benchmark"], record["base"].lower())
            if record["lane"] == "pareto":
                definition = (record["field"], record["scale"])
                if definitions.setdefault(key, definition) != definition:
                    raise ValueError("Pareto field or scale changed within one benchmark")
        except ValueError as exc:
            raise ValueError(f"tool record {index}: {exc}") from exc
        row = dict(record, speed=speed)
        rows.append(row)
        groups[key].append(row)

    for group in groups.values():
        for row in group:
            row["frontier"] = not any(
                other["speed"] >= row["speed"] and other["error"] <= row["error"]
                and (other["speed"] > row["speed"] or other["error"] < row["error"])
                for other in group
            )
    return sorted(rows, key=lambda row: row["date"], reverse=True)
