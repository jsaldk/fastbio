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


def validate(out, tool, expected):
    _, fields, numeric = TOOLS[tool]
    with out.open(newline="") as src:
        reader = csv.reader(src, delimiter="\t", strict=True)
        header = next(reader, None)
        if header != fields.split():
            raise ValueError(f"{tool} missing or changed prediction columns")
        for i, (key, row) in enumerate(zip(expected, reader, strict=True)):
            if (len(row) != len(header) or row[0] != key
                    or any(not math.isfinite(float(row[j])) for j in numeric)
                    or (tool != "unizyme" and not row[1].strip())):
                raise ValueError(f"{tool} invalid prediction at row {i + 1}")


def measure(tool, phase, command, folder, expected, python):
    label = f"{tool}-{phase}"
    out = folder / (label + ".tsv")
    env = os.environ.copy()
    env.pop("ENZO_PROTT5_CACHE_DIR", None)
    env.pop("ENZO_PROTT5_EXACT", None)
    if phase != "reference":
        env.update(ENZO_PROTT5_EXACT="1", ENZO_PROTT5_CACHE_DIR=str(folder / "cache"))
    args = [python, *command, "--out", str(out)]
    if tool != "light":
        args.extend(["--work", str(folder / label)])
    start = time.perf_counter()
    proc = subprocess.run(args, env=env, stderr=subprocess.PIPE, text=True)
    elapsed = time.perf_counter() - start
    if proc.returncode:
        sys.stderr.write(proc.stderr)
        proc.check_returncode()
    if phase == "reference":
        if "prott5: native catapro-fast (cuda)" not in proc.stderr:
            raise RuntimeError("no native GPU reference result")
        state = "off"
    else:
        events = [event for line in proc.stderr.splitlines() for event in ("hit", "miss")
                  if line.startswith(f"prott5: exact {event} n=")]
        if len(events) != 1:
            raise RuntimeError("expected exactly one cache event")
        state = events[0]
    validate(out, tool, expected)
    return out.read_bytes(), dict(tool=tool, phase=phase, seconds=elapsed, rows=len(expected), cache=state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--unizyme-python", default=sys.executable, help="optional UniZyme interpreter")
    parser.add_argument("--command", action="append", required=True,
                        help="TMbed then Light Attention then optional UniZyme as JSON arrays")
    parser.add_argument("--exclusions", type=Path, help="frozen JSON dictionary of tool to ID to reason")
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

    passed = True
    with tempfile.TemporaryDirectory(dir=args.scratch) as root:
        folder = Path(root)
        # Freeze the panel once across the three phases and all tools.
        frozen = folder / "panel.fa"
        frozen.write_bytes(panel)
        digest = hashlib.sha256(panel).hexdigest()
        for tool, command, expected in jobs:
            command[command.index("--fasta") + 1] = str(frozen)
            python = args.unizyme_python if tool == "unizyme" else sys.executable
            for phase in ("reference", "cold" if tool == "tmbed" else "cross_tool", "self_replay"):
                result, measurement = measure(tool, phase, command, folder, expected, python)
                measurement.update(panel_sha256=digest, excluded=len(excluded.get(tool, {})))
                if phase == "reference":
                    ref = result
                else:
                    # UniZyme can have a distinct encoder batch after structure filtering.
                    required = "miss" if phase == "cold" else "hit"
                    if phase == "cross_tool" and tool == "unizyme":
                        required = None
                    measurement.update(byte_equal=result == ref, required_cache=required)
                    passed &= result == ref and (required is None or measurement["cache"] == required)
                print(json.dumps(measurement), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
