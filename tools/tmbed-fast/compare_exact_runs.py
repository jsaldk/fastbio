"""Compare retained benchmark outputs with the original, uncached TSVs.

Run on the same host as the two --private-dir captures. Only aggregate
counts leave this process. No model loads or GPU work.
"""
import argparse
import hashlib
import json
from pathlib import Path

from bench_exact_cache import TOOLS, difference, expected_ids, inspect_output


def compare(panel, pin, stock, trial, exclusions):
    data = panel.read_bytes()
    if hashlib.sha256(data).hexdigest() != pin or stock.samefile(trial):
        raise ValueError("use a pinned panel and distinct captures")
    if not isinstance(exclusions, dict) or set(exclusions).difference(TOOLS):
        raise ValueError("invalid exclusion list")
    result = {}
    seen = set()
    for tool in TOOLS:
        keys = expected_ids(data, exclusions.get(tool, {}))
        first = stock / f"{tool}-reference.tsv"
        baseline, _ = inspect_output(first, tool, keys)
        checks = {}
        for arm, folder in (("original", stock), ("candidate", trial)):
            for phase in ("reference", "uncached_repeat", "cold" if tool == "tmbed" else "cross_tool",
                          "self_replay"):
                path = folder / f"{tool}-{phase}.tsv"
                info = path.stat()
                identity = (info.st_dev, info.st_ino)
                if identity in seen or path.is_symlink():
                    raise ValueError("aliased prediction capture")
                seen.add(identity)
                rows, _ = inspect_output(path, tool, keys)
                checks[f"{arm}_{phase}"] = dict(byte_equal=path.read_bytes() == first.read_bytes(),
                                                **difference(tool, baseline, rows))
        result[tool] = dict(rows=len(keys), checks=checks,
                            exact=all(c["byte_equal"] for c in checks.values()))
    return dict(panel_sha256=pin, tools=result, exact=all(r["exact"] for r in result.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", required=True, type=Path)
    p.add_argument("--pin", required=True, help="frozen FASTA SHA256 from the independent job plan")
    p.add_argument("--stock", required=True, type=Path, help="original --private-dir")
    p.add_argument("--trial", required=True, type=Path, help="candidate --private-dir")
    p.add_argument("--exclusions", type=Path, help="same predeclared exclusions used in both captures")
    args = p.parse_args()
    report = compare(args.panel, args.pin, args.stock, args.trial,
                     json.loads(args.exclusions.read_text()) if args.exclusions else {})
    print(json.dumps(report, allow_nan=False))
    raise SystemExit(0 if report["exact"] else 1)
