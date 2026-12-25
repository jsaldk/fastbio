"""Bounded decoder-window search. Replay all local claim transitions in Rust."""
import argparse
from collections import deque
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2] / "tools/fastgz/src"


def explore(workers, total, atomic):
    window = workers * 4
    start = (0, 0, (total,) * workers)
    paths = {start: ()}
    queue = deque([start])
    cases = set()
    while queue:
        state = queue.popleft()
        cursor, written, seen = state
        if cursor - written > window:
            return len(paths), cases, paths[state]

        def add(label, target):
            if target not in paths:
                paths[target] = paths[state] + (label,)
                queue.append(target)

        if written < cursor:
            add("retire", (cursor, written + 1, seen))
        for i, index in enumerate(seen):
            def update(value):
                return seen[:i] + (value,) + seen[i + 1:]
            if index == total:
                if cursor < total:
                    allowed = cursor < written + window
                    cases.add((cursor, cursor, written, window, allowed))
                    if allowed:
                        add(f"read{i}={cursor}", (cursor, written, update(cursor)))
            else:
                ok = index == cursor or not atomic
                if atomic:
                    cases.add((cursor, index, written, window, ok))
                add(f"claim{i}@{cursor}" if ok else f"retry{i}",
                    (min(total, cursor + int(ok)), written, update(total)))
    if (total, total, (total,) * workers) not in paths:
        raise RuntimeError("no completed execution")
    return len(paths), cases, None


def replay(cases):
    # Compile the actual helper in isolation, without the compressor dependencies.
    source = (ROOT / "gzip/window.rs").read_text()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "check.rs"
        exe = Path(tmp) / "check"
        path.write_text(source + """
fn main() {
    for line in std::io::stdin().lines() {
        let v: Vec<usize> = line.unwrap().split_whitespace()
            .map(|x| x.parse().unwrap()).collect();
        let next = AtomicUsize::new(v[0]);
        let ok = reserve(&next, v[1], v[2], v[3]);
        assert_eq!(ok, v[4] == 1, "{:?}", v);
        assert_eq!(next.load(Ordering::Relaxed), v[0] + v[4]);
    }
}
""")
        subprocess.run(["rustc", "--edition=2021", path, "-o", exe], check=True, timeout=60)
        rows = "".join(" ".join(str(int(x)) for x in row) + "\n" for row in sorted(cases))
        subprocess.run([exe], input=rows, text=True, timeout=20, check=True)
    print(f"Rust replay passed for {len(cases)} distinct reservation decisions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rust", action="store_true", help="also replay against the Rust helper")
    args = parser.parse_args()
    rust = (ROOT / "gzip.rs").read_text()
    if (rust.count("if !window::reserve(next_idx_ref, idx, written, window)") != 2
            or rust.count("let window = threads * 4;") != 2):
        raise SystemExit("recheck model against both Rust reservation loops")
    cases = set()
    for workers in (2, 3):
        total = workers * 4 + 2
        _, _, trace = explore(workers, total, False)
        if not trace:
            raise SystemExit("failed to detect non-atomic claim control")
        print(f"{workers} workers: fetch_add counterexample", *trace)
        count, trials, violation = explore(workers, total, True)
        if violation:
            raise SystemExit(f"CAS counterexample: {violation}")
        cases.update(trials)
        print(f"{workers} workers: {count} reachable CAS states, bound holds")
    if args.rust:
        replay(cases)
