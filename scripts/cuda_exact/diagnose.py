"""Read existing encoder receipts, including incomplete runs. No GPU or writes."""
import json
from pathlib import Path
import re
import struct
import sys


def locate(path, offset):
    """Classify a byte in the original Squidly ESM2EMBS file."""
    with path.open("rb") as f:
        if f.read(8) != b"ESM2EMBS":
            return {}
        count, width = struct.unpack("<II", f.read(8))
        if offset < 16 or not width:
            return dict(field="header")
        for record in range(count):
            (length,) = struct.unpack("<I", f.read(4))
            f.seek(length, 1)
            (tokens,) = struct.unpack("<I", f.read(4))
            byte = offset - f.tell()
            if byte < 0:
                return dict(field="record_metadata", record=record)
            if byte < tokens * width * 4:
                token, channel = divmod(byte // 4, width)
                return dict(field="fp32", record=record, token=token, channel=channel,
                            word_offset=offset - byte % 4)
            f.seek(tokens * width * 4, 1)
        return dict(field="tail")


def difference(a, b):
    with a.open("rb") as x, b.open("rb") as y:
        offset = 0
        while True:
            left, right = x.read(1 << 20), y.read(1 << 20)
            if left != right:
                i = next((i for i, pair in enumerate(zip(left, right)) if pair[0] != pair[1]),
                         min(len(left), len(right)))
                at = offset + i
                info = dict(offset=at, sizes=[a.stat().st_size, b.stat().st_size])
                try:
                    info.update(locate(a, at))
                except (struct.error, OSError):
                    info["field"] = "invalid_metadata"
                if "word_offset" in info:
                    x.seek(info["word_offset"])
                    y.seek(info["word_offset"])
                    info["word_hex_le"] = [x.read(4).hex(), y.read(4).hex()]
                return info
            if not left:
                return None
            offset += len(left)


def inspect(root):
    paths = {}
    for i in range(4):
        for suffix in ("bin", "npy"):
            path = root / f"{i}.{suffix}"
            if path.exists():
                paths[i] = path
    if 0 not in paths or len(paths) < 2:
        raise ValueError("need a control file and at least one other output")
    logs = {i: (root / f"{i}.log").read_text() for i in paths}
    rows = {}
    for i, log in logs.items():
        rows[i] = dict(device=re.findall(r"^fastbio_lt sm=.+$", log, re.M),
                       batch=re.findall(r"^fastbio_lt tuned=\d graph=(\d) checked=(\d+)", log, re.M),
                       incumbent=re.findall(r"^fastbio_lt incumbent=.+$", log, re.M),
                       natural=re.findall(r"^fastbio_lt natural=(\d+)$", log, re.M))
    checks = []
    for a, b in ((0, 3), (0, 1), (0, 2), (1, 2)):
        if a not in paths or b not in paths:
            continue
        def same(key):
            u, v = rows[a][key], rows[b][key]
            return u == v if u and v else None
        checks.append(dict(pair=[a, b], same_device=same("device"), same_batches=same("batch"),
                           same_incumbents=same("incumbent"), file_diff=difference(paths[a], paths[b])))
    return dict(control_repeat_available=3 in paths, comparisons=checks, evidence=rows)


if __name__ == "__main__":
    print(json.dumps(inspect(Path(sys.argv[1])), indent=2))
