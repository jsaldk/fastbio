"""Find untested lines and branch outcomes, then select complementary test cases."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path


def integer(value, *, minimum=0):
    if isinstance(value, str) and value.isascii() and value.isdigit():
        value = int(value)
    if type(value) is not int or value < minimum:
        raise ValueError(f"invalid coverage number: {value!r}")
    return value


def lcov(stream):
    source = None
    for raw in stream:
        row = raw.rstrip("\r\n")
        tag, _, data = row.partition(":")
        if tag == "SF":
            if source is not None or not data.strip():
                raise ValueError("invalid or unclosed source record")
            source = data
            counts = Counter()
        elif row == "end_of_record":
            if source is None:
                raise ValueError("unexpected end_of_record")
            source = None
        elif tag in ("DA", "BRDA", "LF", "BRF"):
            if source is None:
                raise ValueError(f"{tag} outside source record")
            if tag in ("LF", "BRF"):
                if integer(data) != counts[tag]:
                    raise ValueError(f"incomplete {tag} record for {source}")
                continue
            fields = data.split(",")
            line = integer(fields[0], minimum=1)
            if tag == "DA" and len(fields) in (2, 3):
                counts["LF"] += 1
                yield (source, line, ""), integer(fields[1])
            elif tag == "BRDA" and len(fields) == 4:
                _, block, branch, taken = fields
                edge = f"{integer(block)}:{integer(branch)}"
                counts["BRF"] += 1
                yield (source, line, edge), 0 if taken == "-" else integer(taken)
            else:
                raise ValueError(f"invalid {tag} record")
    if source is not None:
        raise ValueError(f"truncated report for {source}")


def gcov(stream):
    data = json.load(stream)
    if data["format_version"] not in ("1", "2"):
        raise ValueError("expected gcov JSON version 1 or 2")
    for record in data["files"]:
        source = record["file"]
        if not isinstance(source, str) or not source.strip():
            raise ValueError("empty gcov source")
        for entry in record["lines"]:
            line = integer(entry["line_number"], minimum=1)
            yield (source, line, ""), integer(entry["count"])
            # Branch ordinals belong to a function, including template instances.
            for index, edge in enumerate(entry["branches"]):
                key = f"{entry.get('function_name', '')}#{index}"
                yield (source, line, key), integer(edge["count"])


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    parser = gcov if path.name.endswith((".json", ".json.gz")) else lcov
    points = {}
    try:
        with opener(path, "rt", encoding="utf-8") as stream:
            for location, count in parser(stream):
                points[location] = points.get(location, False) or count > 0
        if not points or not any(not edge for _, _, edge in points):
            raise ValueError("no instrumented lines")
    except (OSError, EOFError, ValueError, TypeError, KeyError, AttributeError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    return parser.__name__, points


def lines(points):
    return sum(not edge for _, _, edge in points)


def analyze(tool, baseline, cases, budget=None, limit=100):
    fmt, original = read(baseline)
    missing = {point for point, covered in original.items() if not covered}
    gains = {}
    for name, path in sorted(cases.items()):
        kind, sample = read(path)
        if fmt != kind or original.keys() != sample.keys():
            raise ValueError(f"{path}: incompatible source lines or branches, "
                             "export all cases from the same instrumented build")
        gains[name] = {point for point in missing if sample[point]}

    summary = {"format": fmt, "cases": len(cases), "lines": lines(original),
               "branches": len(original) - lines(original),
               "uncovered_lines": lines(missing),
               "uncovered_branches": len(missing) - lines(missing)}
    rows = []
    # The first maximum wins, so ties follow case name even on different hosts.
    while gains and (budget is None or len(rows) < budget):
        name = max(gains, key=lambda n: len(gains[n] & missing))
        new = gains.pop(name) & missing
        if not new:
            break
        rows.append({"type": "selection", "rank": len(rows) + 1, "case": name,
                     "new_lines": lines(new), "new_branches": len(new) - lines(new)})
        missing.difference_update(new)

    summary.update(selected=len(rows), remaining_lines=lines(missing),
                   remaining_branches=len(missing) - lines(missing))
    sites = Counter((source, line) for source, line, _ in missing)
    ranked = sorted(sites, key=lambda site: (-sites[site], site))
    for source, line in ranked[:limit]:
        uncovered = (source, line, "") in missing
        rows.append({"type": "gap", "file": source, "line": line,
                     "uncovered_line": uncovered,
                     "uncovered_branches": sites[source, line] - int(uncovered)})
    summary["omitted_gap_sites"] = max(0, len(sites) - limit)
    return {"tool": tool, "kind": "coverage", "summary": summary, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--cases", type=Path, help="directory of per-case reports")
    parser.add_argument("--case", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--budget", type=int, help="maximum cases to retain")
    parser.add_argument("--limit", type=int, default=100, help="maximum gap rows")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.limit < 0 or (args.budget is not None and args.budget < 0):
        parser.error("limit and budget must be nonnegative")
    cases = {}
    try:
        if args.cases:
            formats = (".info", ".lcov", ".info.gz", ".lcov.gz", ".gcov.json", ".gcov.json.gz")
            for path in args.cases.iterdir():
                if path.is_file() and path.name.endswith(formats) and not path.samefile(args.baseline):
                    cases[path.name] = path
            if not cases:
                parser.error("no candidate coverage reports found")
        for spec in args.case:
            name, _, filename = spec.partition("=")
            if not name.strip() or not filename or name in cases:
                parser.error(f"invalid or duplicate case: {spec}")
            cases[name] = Path(filename)
        if args.out.exists() and any(args.out.samefile(p) for p in (args.baseline, *cases.values())):
            parser.error("output would overwrite an input report")
        result = analyze(args.tool, args.baseline, cases, args.budget, args.limit)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
