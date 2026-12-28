#!/usr/bin/env python3
"""Check asm_stock_eval against an independent scalar parse of the pinned model.

Run from experiments/asm-search with build/stock-asm/data/evalue_nn.kerasify populated.
No third-party packages required. No test code enters the search executables.
"""
import ctypes as c
import math
from pathlib import Path
import random
import struct
import subprocess as sp
import tempfile

HERE = Path(__file__).resolve().parent
BLOB = "8463f6d19d9cb4ed6e11dcd69e3950129abec369"


def parse_model(data):
    count, = struct.unpack_from("<I", data)
    offset = 4
    layers = []
    for _ in range(count):
        kind, m, n, k = struct.unpack_from("<4I", data, offset)
        assert kind == 1 and n == k
        offset += 16
        weights = struct.unpack_from(f"<{m*n}f", data, offset)
        offset += 4*m*n
        bias = struct.unpack_from(f"<{n}f", data, offset)
        offset += 4*n
        activation, = struct.unpack_from("<I", data, offset)
        offset += 4
        layers.append((m,n,weights,bias,activation))
    assert offset == len(data)
    assert [(m,n,a) for m,n,_,_,a in layers] == [
        (22,128,2), (128,128,2), (128,128,2), (128,2,1)]
    return layers


def predict(layers, seq):
    values = [seq.count(i) for i in range(21)] + [len(seq)]
    f = lambda x: c.c_float(x).value
    for m,n,weights,bias,activation in layers:
        y = []
        for j in range(n):
            acc = 0.0
            for i in range(m):
                acc = f(acc + f(values[i]*weights[i*n+j]))
            acc = f(acc+bias[j])
            y.append(max(0.0,acc) if activation == 2 else acc)
        values = y
    return (values[0]*0.03260331312698818 + 0.17518475184751847,
            values[1]*0.4353169278257701 - 2.5569312493124934)


def reference(lam, mu, score, residues):
    h = lam*(score-mu)
    if h > 10:
        logp = -h
    elif h < -2.5:
        logp = -math.exp(-math.exp(-h)) if h > -700 else 0.0
    else:
        logp = math.log(1.0-math.exp(-math.exp(-h)))
    return math.pow(math.exp(logp+math.log(residues)),0.32)


def check(fn, layers):
    fn.restype = c.c_double
    fn.argtypes = [c.c_char_p,c.c_int64,c.c_int32,c.c_int64,c.c_void_p]
    out = c.create_string_buffer(80)
    rng = random.Random(261228)
    seqs = [bytes(range(21)), b"\x14"*247, b"\x01", b"\x00"*32]
    seqs += [bytes(rng.randrange(21) for _ in range(k))
             for k in (7,63,128,247,321,710,1600,4097)]
    checks = 0
    changed = 0
    for seq in seqs:
        lam, mu = predict(layers, seq)
        scores = {-500, -25, 0, 5, 80, 204, 1639, 1672, 2000, 30000}
        scores.update(round(h/lam+mu)+i for i in (-1,0,1) for h in (-2.5,0,10))
        for score in sorted(scores):
            for size in (1,494,1_000_000,1<<34):
                expected = reference(lam,mu,score,size)
                out.raw = b"\xff"*80
                actual = fn(seq,len(seq),score,size,out)
                case = len(seq),score,size,expected,actual
                assert math.isclose(actual,expected,rel_tol=4e-13,abs_tol=0),case
                assert out.value == f"{expected:.3E}".encode(),(case,out.value)
                assert out.raw[64:] == b"\xff"*16
                checks += 1
                changed += actual != expected
    for seq,n,db in ((None,1,1),(b"",0,1),(b"\x15",1,1),(b"A",1,1),(b"\x00",1,0)):
        out.raw = b"\xff"*80
        assert math.isnan(fn(seq,n,30,db,out)) and out.value == b""
    assert math.isnan(fn(b"\0",1,30,1,None))
    print("PASS",checks,"stock E-value text and numeric checks, 6 bad inputs,",
          changed,"binary64 differences vs host libm")


def main():
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    model = HERE/"build"/"stock-asm"/"data"/"evalue_nn.kerasify"
    if sp.check_output(["git","hash-object",model],text=True).strip() != BLOB:
        raise ValueError("unexpected evalue_nn.kerasify revision")
    layers = parse_model(model.read_bytes())
    with tempfile.TemporaryDirectory() as work:
        objects = []
        for name in ("stats", "stock_eval"):
            obj = Path(work)/(name+".o")
            sp.run(["as","--64","--fatal-warnings","-I",model.parent.parent,
                    "-o",obj,HERE/(name+".s")],check=True)
            objects.append(obj)
        lib = Path(work)/"test.so"
        sp.run(["ld","-shared","-Bsymbolic","-z","defs","-z","noexecstack",
                "-o",lib,*objects],check=True)
        check(c.CDLL(str(lib)).asm_stock_eval,layers)


if __name__ == "__main__":
    main()
