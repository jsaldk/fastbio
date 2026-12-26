"""Audit native TSV output and cache reuse on a fixed, ordered FASTA panel."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


# Runner, required header, numeric columns.
TOOLS = {
    "tmbed": ("tmbed_run.py", "key tm_class n_tm_helices n_tm_strands tm_segments", (2, 3)),
    "light": ("localisation_run.py", "key location location_probability p_extracellular", (2, 3)),
    "unizyme": ("unizyme_run.py", "key ph_opt t_opt tm solubility plddt", (1, 2, 3, 4, 5)),
}


def expected_ids(panel, exclusions):
    headers = [s[1:].split() for s in panel.decode().splitlines() if s.startswith(">")]
    if not headers or not all(headers):
        raise ValueError("empty panel or ID")
    ids = [row[0] for row in headers]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate panel IDs")
    if (not isinstance(exclusions, dict) or set(exclusions).difference(ids)
            or not all(isinstance(s, str) and s.strip() for s in exclusions.values())):
        raise ValueError("exclusions must map known IDs to nonempty reasons")
    expected = [key for key in ids if key not in exclusions]
    if not expected:
        raise ValueError("all inputs excluded")
    return expected


UNCACHED = {"reference", "uncached_repeat"}


def preserve(root, name, data):
    if root is not None:
        with os.fdopen(os.open(root / name, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as stream:
            stream.write(data)


def inspect_output(out, tool, expected):
    _, fields, numeric = TOOLS[tool]
    with out.open(newline="") as src:
        reader = csv.reader(src, delimiter="\t", strict=True)
        header = next(reader, None)
        rows = list(reader)
    keys = [row[0] if row else "" for row in rows]
    invalid = 0
    for row in rows:
        try:
            if (len(row) != len(fields.split()) or any(not math.isfinite(float(row[j])) for j in numeric)
                    or (tool != "unizyme" and not row[1].strip())):
                invalid += 1
        except ValueError:
            invalid += 1
    summary = dict(rows=len(rows), schema_ok=header == fields.split(), invalid_rows=invalid,
                   missing_ids=len(set(expected) - set(keys)), unexpected_ids=len(set(keys) - set(expected)),
                   duplicate_ids=len(keys) - len(set(keys)), ordered_ids_equal=keys == expected)
    if invalid or not summary["schema_ok"] or keys != expected:
        # Keep identifiers and predictions out of the scheduler log.
        raise ValueError(f"{tool} invalid output: {json.dumps(summary)}")
    return rows, summary


def difference(tool, ref, observed):
    _, fields, numeric = TOOLS[tool]
    names = fields.split()
    counts = dict(changed_rows=0, label_changes=0, numeric_changes=0, numeric_text_only=0,
                  signed_zero_changes=0, max_abs={names[j]: 0.0 for j in numeric})
    for left, right in zip(ref, observed, strict=True):
        counts["changed_rows"] += int(left != right)
        for j, (a, b) in enumerate(zip(left, right, strict=True)):
            if a == b:
                continue
            if j not in numeric:
                counts["label_changes"] += 1
                continue
            x, y = float(a), float(b)
            if x == y:
                if x == 0 and math.copysign(1, x) != math.copysign(1, y):
                    counts["signed_zero_changes"] += 1
                else:
                    counts["numeric_text_only"] += 1
            else:
                counts["numeric_changes"] += 1
                delta = abs(x - y)
                if not math.isfinite(delta):
                    raise ValueError("nonfinite numeric difference")
                counts["max_abs"][names[j]] = max(counts["max_abs"][names[j]], delta)
    return counts


def audit_event(stderr):
    events = [line for line in stderr.splitlines() if line.startswith("prott5: audit ")]
    if not events:
        return None
    if len(events) != 1:
        raise RuntimeError("ambiguous embedding audit")
    try:
        event = dict(token.split("=", 1) for token in events[0].split()[2:])
    except ValueError:
        raise RuntimeError("invalid embedding audit") from None
    if set(event) != {"inputs", "unordered", "embeddings"} or any(
            len(x) != 64 or set(x).difference("0123456789abcdef") for x in event.values()):
        raise RuntimeError("invalid embedding audit")
    return event


def compare_audit(a, b):
    if a is None or b is None:
        return None
    return {key: a[key] == b[key] for key in a}


def measure(tool, phase, command, folder, expected, python, private):
    label = f"{tool}-{phase}"
    out = folder / (label + ".tsv")
    env = os.environ.copy()
    env.pop("ENZO_PROTT5_CACHE_DIR", None)
    env.pop("ENZO_PROTT5_EXACT", None)
    env["ENZO_PROTT5_AUDIT"] = "1"
    if phase not in UNCACHED:
        env.update(ENZO_PROTT5_EXACT="1", ENZO_PROTT5_CACHE_DIR=str(folder / "cache"))
    args = [python, *command, "--out", str(out)]
    if tool != "light":
        args.extend(["--work", str(folder / label)])
    start = time.perf_counter()
    proc = subprocess.run(args, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, umask=0o077)
    elapsed = time.perf_counter() - start
    preserve(private, label + ".stderr", proc.stderr.encode())
    if proc.returncode:
        raise RuntimeError(f"{label} exited with status {proc.returncode}")
    data = out.read_bytes()
    preserve(private, label + ".tsv", data)
    if phase in UNCACHED:
        if "prott5: native catapro-fast (cuda)" not in proc.stderr:
            raise RuntimeError("no native GPU reference result")
        state = "off"
    else:
        events = [event for line in proc.stderr.splitlines() for event in ("hit", "miss")
                  if line.startswith(f"prott5: exact {event} n=")]
        if len(events) != 1:
            raise RuntimeError("expected exactly one cache event")
        state = events[0]
    audit = audit_event(proc.stderr)
    rows, summary = inspect_output(out, tool, expected)
    return data, rows, audit, dict(tool=tool, phase=phase, seconds=elapsed, cache=state, audit=audit, **summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--unizyme-python", default=sys.executable, help="optional UniZyme interpreter")
    parser.add_argument("--command", action="append", required=True,
                        help="TMbed then Light Attention then optional UniZyme as JSON arrays")
    parser.add_argument("--exclusions", type=Path, help="frozen JSON dictionary of tool to ID to reason")
    parser.add_argument("--private-dir", type=Path, help="new owner-only directory for raw TSV and stderr")
    args = parser.parse_args()
    if len(args.command) not in (2, 3):
        parser.error("require TMbed and Light Attention, optionally UniZyme")
    tools = list(TOOLS)[:len(args.command)]
    excluded = json.loads(args.exclusions.read_text()) if args.exclusions else {}
    if not isinstance(excluded, dict) or set(excluded).difference(tools):
        parser.error("unknown tool in exclusions")
    panel = None
    jobs = []
    for tool, raw in zip(tools, args.command):
        command = json.loads(raw)
        if (not isinstance(command, list) or not command or not all(isinstance(x, str) for x in command)
                or Path(command[0]).name != TOOLS[tool][0] or command.count("--fasta") != 1
                or any(x.split("=")[0] in ("--out", "--work") or x.startswith("--fasta=") for x in command)):
            parser.error(f"invalid {tool} command, use --fasta PATH and omit --out and --work")
        fasta = Path(command[command.index("--fasta") + 1])
        data = fasta.read_bytes()
        if panel is not None and data != panel:
            parser.error("all tools must use the same ordered FASTA")
        panel = data
        jobs.append((tool, command, expected_ids(data, excluded.get(tool, {}))))

    if args.private_dir:
        args.private_dir.mkdir(mode=0o700, exist_ok=False)
        if args.private_dir.stat().st_mode & 0o077:
            parser.error("private output directory is accessible to other users")
    passed = True
    with tempfile.TemporaryDirectory(dir=args.scratch) as root:
        folder = Path(root)
        # Freeze the panel once across all phases and all tools.
        frozen = folder / "panel.fa"
        frozen.write_bytes(panel)
        digest = hashlib.sha256(panel).hexdigest()
        for tool, command, expected in jobs:
            command[command.index("--fasta") + 1] = str(frozen)
            python = args.unizyme_python if tool == "unizyme" else sys.executable
            for phase in ("reference", "uncached_repeat", "cold" if tool == "tmbed" else "cross_tool",
                          "self_replay"):
                result, rows, audit, measurement = measure(tool, phase, command, folder, expected, python,
                                                          args.private_dir)
                measurement.update(panel_sha256=digest, excluded=len(excluded.get(tool, {})),
                                   autotune_disabled_request=os.getenv("CATAPRO_DISABLE_AUTOTUNE") == "1")
                if phase == "reference":
                    ref, ref_rows, ref_audit = result, rows, audit
                else:
                    required = {"uncached_repeat": "off", "cold": "miss", "self_replay": "hit",
                                "cross_tool": None if tool == "unizyme" else "hit"}[phase]
                    comparison = compare_audit(ref_audit, audit)
                    measurement.update(byte_equal=result == ref, required_cache=required,
                                       vs_reference=difference(tool, ref_rows, rows), audit_equal=comparison)
                    passed &= result == ref and (required is None or measurement["cache"] == required)
                    if comparison is not None:
                        passed &= all(comparison.values())
                    elif ref_audit is not audit:
                        passed = False
                    if phase in {"cold", "cross_tool"}:
                        cached, cached_rows = result, rows
                        if phase == "cold":
                            first_audit = audit
                        else:
                            match = compare_audit(first_audit, audit)
                            measurement["vs_tmbed_audit"] = match
                            if measurement["cache"] == "hit":
                                passed &= (all(match.values()) if match is not None else first_audit is audit)
                    elif phase == "self_replay":
                        measurement.update(cached_repeat_equal=result == cached,
                                           vs_first_cached=difference(tool, cached_rows, rows))
                print(json.dumps(measurement, allow_nan=False), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
