"""Bundle local execution samples and diagnostic reports into an offline explorer."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
REPORTS = ("coverage", "divergence", "profile")
SAMPLE = re.compile(r"\s*(\d+\.\d+):\s+((?:0x)?[a-fA-F0-9]+)\s+(.+)\s*$")


def catalog(root=ROOT):
    """Use both public catalogs, including Python runners and optional tools."""
    readme = (root / "README.md").read_text(encoding="utf-8")
    native, mark, runners = readme.partition('<tbody id="python-runners">')
    if not mark:
        raise ValueError("Python runner catalog not found")
    runners, _, notes = runners.partition("</tbody>")
    additional = (root / "ADDITIONAL.md").read_text(encoding="utf-8")
    tools = {}
    for group, text in [("Native", native), ("Python", runners), ("Additional", additional)]:
        names = set(re.findall(r"tools/([\w.-]+)/README\.md", text))
        if not names or names.intersection(tools):
            raise ValueError(f"empty or overlapping {group} catalog")
        tools.update((name, group) for name in sorted(names))
    for name in sorted(set(re.findall(r"tools/([\w.-]+)/README\.md", notes))):
        tools.setdefault(name, "Opt-in")
    # Include standalone tools that have not entered either catalog yet.
    for path in sorted((root / "tools").glob("*/README.md")):
        tools.setdefault(path.parent.name, "Other")
    return tools


def split_image(value):
    """Split the balanced final DSO field, preserving parentheses on either side."""
    if value.endswith(")"):
        depth = 0
        for index in range(len(value) - 1, -1, -1):
            depth += (value[index] == ")") - (value[index] == "(")
            if depth == 0:
                if index > 0 and value[index - 1].isspace() and value[:index].strip():
                    return value[:index].strip(), value[index + 1:-1]
                break
    raise ValueError(f"expected a final parenthesized image in {value!r}")


def samples(path):
    """Parse perf script -F time,ip,sym,dso. Keep distinct DSOs and symbols."""
    with path.open(encoding="utf-8") as stream:
        for i, line in enumerate(stream, 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            match = SAMPLE.fullmatch(line)
            if not match:
                raise ValueError(f"{path}:{i}: expected perf script -F time,ip,sym,dso")
            time, ip, value = match.groups()
            symbol, dso = split_image(value.rstrip())
            yield float(time), (dso, symbol if symbol != "[unknown]" else f"[unknown] {ip}")


def timeline(path, limit=48, bins=32):
    # Two passes avoid retaining one Python object per sample.
    counts = Counter()
    start, end = float("inf"), 0.0
    for time, symbol in samples(path):
        start, end = min(start, time), max(end, time)
        counts[symbol] += 1
    if not counts:
        raise ValueError(f"{path}: no samples")
    top = counts.most_common(limit)
    buckets = {key: [0] * bins for key, _ in top}
    total = sum(counts.values())
    all_bins = [0] * bins
    for time, symbol in samples(path):
        i = min(bins - 1, int((time - start) * bins / (end - start))) if end > start else 0
        all_bins[i] += 1
        if symbol in buckets:
            buckets[symbol][i] += 1
    rows = []
    for (dso, name), count in top:
        slots = buckets[dso, name]
        if sum(slots) != count:
            raise ValueError("trace changed while reading")
        rows.append(dict(symbol=name, image=dso, count=count, bins=slots))
    if sum(all_bins) != total:
        raise ValueError("trace changed while reading")
    return dict(kind="samples", summary=dict(samples=total, symbols=len(counts),
                omitted_samples=total - sum(n for _, n in top),
                span_ms=round((end - start) * 1000, 3)), rows=rows, bins=all_bins)


def report(path):
    item = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(item, dict) or item.get("kind") not in REPORTS:
        raise ValueError(f"{path}: unknown report kind")
    if not isinstance(item.get("rows"), list) or not item.get("summary"):
        raise ValueError(f"{path}: expected rows and summary")
    for record in [item["summary"], *item["rows"]]:
        if not isinstance(record, dict) or any(isinstance(v, (dict, list)) for v in record.values()):
            raise ValueError(f"{path}: records must have scalar fields")
    # Do not embed raw arguments, per-run samples or arbitrary extension fields.
    return item.get("tool"), {k: item[k] for k in ("kind", "summary", "rows")}


def completed_profile(item):
    """Only count entire trial reports. Input and executable provenance need separate review."""
    if item["kind"] != "profile" or not item["rows"]:
        return False
    count = item["summary"].get("pairs_requested")
    return (type(count) is int and count >= 4 and count % 2 == 0
            and not item["summary"].get("invalid_baseline")
            and all(row.get("status") in ("eligible", "no win") and row.get("pairs") == count
                    for row in item["rows"]))


def assemble(paths, traces):
    tools = catalog()
    reports = {}

    def add(tool, path, item):
        if not isinstance(tool, str) or tool not in tools:
            raise ValueError(f"{path}: unknown tool {tool!r}")
        item["label"] = path.name
        reports.setdefault(tool, []).append(item)

    for path in paths:
        tool, item = report(path)
        add(tool, path, item)
    for spec in traces:
        tool, sep, filename = spec.partition("=")
        if not sep or not filename:
            raise ValueError("--samples expects TOOL=PATH")
        path = Path(filename)
        add(tool, path, timeline(path))
    listed = [name for name, group in tools.items() if group in ("Native", "Python", "Additional")]
    timed = [name for name in listed if any(map(completed_profile, reports.get(name, [])))]
    return dict(tools=tools, reports=reports, catalog_count=len(listed), timed_tools=timed)


def render(data):
    template = Path(__file__).with_name("explorer.html").read_text(encoding="utf-8")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return template.replace("/*REPORT_DATA*/", payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", action="append", default=[], metavar="TOOL=PATH")
    parser.add_argument("--out", type=Path, help="new offline HTML file")
    parser.add_argument("--inventory", action="store_true", help="print TSV evidence counts")
    parser.add_argument("reports", type=Path, nargs="*")
    args = parser.parse_args()
    if not args.inventory and not args.out:
        parser.error("use --out or --inventory")
    try:
        data = assemble(args.reports, args.samples)
        if args.out:
            html = render(data)
            with args.out.open("x", encoding="utf-8") as dest:
                dest.write(html)
        if args.inventory:
            fields = ("samples", *REPORTS)
            print("tool", "group", *fields, "completed_profiles", sep="\t")
            for tool, group in data["tools"].items():
                counts = Counter(x["kind"] for x in data["reports"].get(tool, []))
                complete = sum(map(completed_profile, data["reports"].get(tool, [])))
                print(tool, group, *(counts[k] for k in fields), complete, sep="\t")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
