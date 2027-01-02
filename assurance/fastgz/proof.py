"""Check the BGZF BSIZE arithmetic with local Z3 (CLI or shared library).

This models the size guard and two arithmetic expressions only. The source
checks below flag drift in those expressions. They do not prove Rust control
flow, the codec, or that a compressed member is otherwise valid.
"""

import ctypes as ct
import ctypes.util
from pathlib import Path
import re
import shutil
import subprocess


SOURCE = Path(__file__).resolve().parents[2] / "tools/fastgz/src/gzip.rs"


def constants(source):
    # Reject unrecognized syntax instead of silently checking stale constants.
    source = " ".join(re.sub(r"//[^\n]*", "", source).split())

    def number(pattern):
        found = re.findall(pattern, source)
        if len(found) != 1:
            raise ValueError(f"review BSIZE model after Rust source change: {pattern}")
        return int(found[0].replace("_", ""))

    limit = number(r"const BGZF_MAX_MEMBER_SIZE: usize = ([0-9_]+);")
    subtract = number(
        r"let bsize_minus_1 = \(member_len - ([0-9_]+)\) as u16; "
        r"let bytes = bsize_minus_1\.to_le_bytes\(\); "
        r"out\[start \+ 16\] = bytes\[0\]; out\[start \+ 17\] = bytes\[1\];"
    )
    add = number(
        r"let raw = u16::from_le_bytes\(\[data\[epos\], data\[epos \+ 1\]\]\) as usize; "
        r"bsize = Some\(raw \+ ([0-9_]+)\);"
    )
    if source.count("let member_len = out.len() - start; if member_len > BGZF_MAX_MEMBER_SIZE {") != 1:
        raise ValueError("review BSIZE guard after Rust source change")
    return limit, subtract, add


def solve(program):
    if shutil.which("z3"):
        return subprocess.run(
            ["z3", "-in"], input=program, text=True, capture_output=True,
            check=True, timeout=15,
        ).stdout
    library = ctypes.util.find_library("z3")
    if not library:
        raise SystemExit("Install z3 or libz3 to run the BSIZE proof")
    z3 = ct.CDLL(library)
    ptr = ct.c_void_p
    for func, args, result in [
        (z3.Z3_mk_config, [], ptr),
        (z3.Z3_mk_context, [ptr], ptr),
        (z3.Z3_del_config, [ptr], None),
        (z3.Z3_del_context, [ptr], None),
        (z3.Z3_eval_smtlib2_string, [ptr, ct.c_char_p], ct.c_char_p),
    ]:
        func.argtypes, func.restype = args, result
    config = z3.Z3_mk_config()
    ctx = z3.Z3_mk_context(config)
    z3.Z3_del_config(config)
    try:
        return z3.Z3_eval_smtlib2_string(ctx, program.encode()).decode()
    finally:
        z3.Z3_del_context(ctx)


def check(source, expected):
    limit, subtract, add = constants(source)
    # The independent wire contract is a little-endian u16 encoding n - 1.
    # All positive lengths are considered, including the 65,536 transition.
    program = f"""
    (set-logic QF_BV)
    (declare-const n (_ BitVec 64))
    (assert (bvugt n (_ bv0 64)))
    (define-fun fits () Bool (bvule n (_ bv{limit} 64)))
    (define-fun wire () (_ BitVec 16) ((_ extract 15 0) (bvsub n (_ bv{subtract} 64))))
    (define-fun raw () (_ BitVec 64) ((_ zero_extend 48) wire))
    (define-fun decoded () (_ BitVec 64) (bvadd raw (_ bv{add} 64)))
    (push)
    (assert (= n (_ bv65536 64)))
    (check-sat)
    (pop)
    (assert (or (distinct fits (bvule n (_ bv65536 64)))
                (and fits (or (distinct raw (bvsub n (_ bv1 64)))
                              (distinct decoded n)))))
    (check-sat)
    """
    if expected == "sat":
        # Demand a specific boundary witness as well as a general counterexample.
        program += "(assert (= n (_ bv65536 64))) (check-sat)"
    result = solve(program).split()
    if result != ["sat", expected] + (["sat"] if expected == "sat" else []):
        raise SystemExit(f"unexpected Z3 verdicts for {(limit, subtract, add)}: {result}")


if __name__ == "__main__":
    rust = SOURCE.read_text(encoding="utf-8")
    check(rust, "unsat")
    print("BSIZE: n=65536 SAT, any size-guard or round-trip violation UNSAT")
    for before, after in [
        ("member_len - 1", "member_len - 0"),
        ("Some(raw + 1)", "Some(raw + 0)"),
        ("BGZF_MAX_MEMBER_SIZE: usize = 65_536", "BGZF_MAX_MEMBER_SIZE: usize = 65_535"),
    ]:
        check(rust.replace(before, after), "sat")
        print(f"BSIZE negative control: {after} counterexample SAT at n=65536")
