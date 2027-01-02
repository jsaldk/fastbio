#!/usr/bin/env python3
"""Compare ordered pairs of existing stage outputs. See divergence.md for examples."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


def compare_bytes(reference, candidate):
    offset = 0
    with reference.open("rb") as left, candidate.open("rb") as right:
        while True:
            a, b = left.read(1 << 20), right.read(1 << 20)
            if a != b:
                offset += next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                               min(len(a), len(b)))
                break
            if not a:
                offset = None
                break
            offset += len(a)
    return dict(reference_bytes=reference.stat().st_size, candidate_bytes=candidate.stat().st_size,
                first_byte_offset=offset, match=offset is None)


def hit_rows(path, fmt):
    columns = 12 if fmt == "m8" else 2
    with path.open(encoding="utf-8") as src:
        for number, line in enumerate(src, 1):
            line = line.removesuffix("\n")
            fields = line.split("\t")
            if len(fields) != columns or not all(f.strip() for f in fields):
                raise ValueError(f"{path}:{number}: expected {columns} nonempty TSV fields")
            try:
                if not all(math.isfinite(float(f)) for f in fields[2:]):
                    raise ValueError
            except ValueError:
                raise ValueError(f"{path}:{number}: invalid m8 number") from None
            yield (fields[0], fields[1]), line


def load_hits(path, fmt):
    """Keep complete rows so duplicates and differences in numeric formatting survive."""
    hits = defaultdict(list)
    for key, line in hit_rows(path, fmt):
        hits[key].append(line)
    return hits


def compare_hits(stage, deficits, absences, details, replay, traces, final):
    name, fmt, reference, candidate = stage
    left, right = load_hits(Path(reference), fmt), load_hits(Path(candidate), fmt)
    # Stream all three snapshots, retaining counts only for final deficits.
    membership = {}
    if final and traces:
        wanted = {k for k in left if len(left[k]) > len(right.get(k, []))}
        for field, path in traces.items():
            membership[field] = Counter(k for k, _ in hit_rows(path, "pairs") if k in wanted)
    totals = dict(exact=0, changed=0, missing=0, extra=0)
    trace_patterns = Counter()
    shared = 0
    examples = []
    for key in sorted(left.keys() | right.keys()):
        a, b = left.get(key, []), right.get(key, [])
        if a and b:
            shared += 1
        # Cancel exact rows first. A changed row consumes one copy on either side.
        residual = Counter(a) - Counter(b)
        exact = len(a) - residual.total()
        totals["exact"] += exact
        if exact == len(a) == len(b):
            continue
        changed = min(len(a), len(b)) - exact
        missing, extra = max(len(a) - len(b), 0), max(len(b) - len(a), 0)
        totals["changed"] += changed
        totals["missing"] += missing
        totals["extra"] += extra
        if missing:
            deficits.setdefault(key, name)
            if not b:
                absences.setdefault(key, name)
            if final and replay:
                for line in sorted(residual.elements())[changed:]:
                    replay.write(line + "\n")
        observed = {field: counts[key] for field, counts in membership.items()} if missing else {}
        if observed and not b:
            pattern = "".join("1" if count else "0" for count in observed.values())
            trace_patterns[pattern] += 1
        if details:
            details.writerow([name, *key, exact, changed, missing, extra,
                              deficits.get(key), absences.get(key), *map(observed.get, traces)])
        if missing and len(examples) < 5:
            examples.append(dict(stage=name, query=key[0][:80], target=key[1][:80],
                                 missing=missing, first_deficit=deficits[key],
                                 first_absent=absences.get(key), **observed))
    matched_rows = totals["exact"] + totals["changed"]
    totals.update(reference_pairs=len(left), candidate_pairs=len(right), shared_pairs=shared,
                  missing_pairs=len(left) - shared, extra_pairs=len(right) - shared,
                  reference_duplicates=matched_rows + totals["missing"] - len(left),
                  candidate_duplicates=matched_rows + totals["extra"] - len(right))
    totals["match"] = not any(totals[k] for k in ("changed", "missing", "extra"))
    if final and traces:
        # Keep report rows flat for the offline viewer. Include unusual paths
        # too, so inconsistent snapshots are visible rather than discarded.
        for i in range(8):
            pattern = f"{i:03b}"
            totals[f"missing_trace_{pattern}"] = trace_patterns[pattern]
    return totals, examples


@contextmanager
def output(path):
    """Keep incomplete exports private until every stage has been parsed."""
    if path is None:
        yield None
        return
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                            delete=False) as handle:
        temp = Path(handle.name)
        try:
            yield handle
            handle.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def run(args):
    names = set()
    inputs = set()
    for name, fmt, left, right in args.stage:
        if not name.strip() or len(name) > 80 or name in names:
            raise ValueError("use unique stage names of 1–80 characters")
        names.add(name)
        if fmt not in ("bytes", "pairs", "m8"):
            raise ValueError(f"unknown format {fmt!r}, expected bytes, pairs or m8")
        inputs.update((Path(left).resolve(), Path(right).resolve()))
    if args.missing and args.stage[-1][1] == "bytes":
        raise ValueError("--missing requires a final m8 or pairs stage")
    traces = {}
    if args.trace_dir:
        if args.stage[-1][1] != "m8":
            raise ValueError("--trace-dir requires a final m8 stage")
        for stage in ("prefilter", "aligned", "retained"):
            path = args.trace_dir / f"{stage}.tsv"
            if not path.is_file():
                raise ValueError(f"expected a trace file at {path}")
            inputs.add(path.resolve())
            traces[f"candidate_{stage}"] = path
    outputs = [p.resolve() for p in (args.out, args.missing, args.details) if p]
    for path in outputs:
        if path in inputs or (path.exists() and
                              (not path.is_file() or any(p.exists() and path.samefile(p) for p in inputs))):
            raise ValueError("outputs must be distinct files, separate from all inputs")
        inputs.add(path)

    rows, deficits, absences = [], {}, {}
    first = None
    with ExitStack() as stack:
        report = stack.enter_context(output(args.out))
        replay = stack.enter_context(output(args.missing))
        detail_file = stack.enter_context(output(args.details))
        writer = csv.writer(detail_file, delimiter="\t", lineterminator="\n") if detail_file else None
        if writer:
            writer.writerow(["stage", "query", "target", "exact", "changed", "missing",
                             "extra", "first_deficit", "first_absent", *traces])
        for stage in args.stage:
            name, fmt, left, right = stage
            if fmt == "bytes":
                counts = compare_bytes(Path(left), Path(right))
                examples = []
            else:
                counts, examples = compare_hits(stage, deficits, absences, writer, replay,
                                                traces, stage is args.stage[-1])
            rows.append(dict(stage=name, format=fmt, **counts))
            rows.extend(examples)
            if first is None and not counts["match"]:
                first = name
        summary = dict(match=first is None, stages=len(names), first_divergence=first)
        json.dump(dict(kind="divergence", tool=args.tool, summary=summary, rows=rows),
                  report, indent=2)
        report.write("\n")
    return int(first is not None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", required=True)
    parser.add_argument("--stage", nargs=4, action="append", required=True,
                        metavar=("NAME", "FORMAT", "REFERENCE", "CANDIDATE"),
                        help="repeat in order, format is bytes, pairs or m8")
    parser.add_argument("--out", type=Path, required=True, help="compact JSON report")
    parser.add_argument("--missing", type=Path, help="final-stage surplus reference rows")
    parser.add_argument("--details", type=Path, help="all differing hit pairs by stage (TSV)")
    parser.add_argument("--trace-dir", type=Path, help="candidate FASTBIO_LINSEARCH_TRACE directory")
    args = parser.parse_args(argv)
    try:
        return run(args)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
