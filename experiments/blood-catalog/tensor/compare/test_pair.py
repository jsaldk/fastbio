"""CPU-only checks. No runner result in this file is GPU evidence."""
import copy
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pair import allocation, compare, read_trace, summarize
from stage import ARMS, SOURCES, generate, once


class Tests(unittest.TestCase):
    def test_selective_substitution(self):
        for tool in SOURCES:
            stock, ptx, audit = [generate(tool, arm) for arm in ARMS]
            for arm, source in zip(ARMS, (stock, ptx, audit)):
                self.assertEqual(source.count('events.save("'+arm+'"'), 1)
                self.assertEqual(source.count("wmma::mma_sync(o_frag"), 1)
                self.assertEqual(source.count("fb_direct_qk<"), int(arm != "wmma"))
                self.assertEqual(source.count("wmma::mma_sync(c_frag"), int(arm != "ptx"))
                self.assertEqual(source.count('asm volatile("trap;")'), int(arm == "audit"))
            for arm in ARMS:
                eager = generate(tool, arm, attention=True)
                self.assertEqual(eager.count("fb_call->mark("), 2)
                self.assertNotIn("if (eng->use_graphs)", eager)
                self.assertIn("FbEvents events(eng->stream, eng->num_layers)", eager)
            with self.assertRaises(ValueError):
                once(stock+stock, "events.stop();", "")

    def test_layout(self):
        # Recover every 16x16 matrix coordinate from its supplying lane.
        q, k, out = set(), set(), set()
        for lane in range(32):
            for i in range(8):
                q.add((lane%16, 8*(lane//16)+i))
                k.add((lane%8+8*(lane//16), (lane&8)+i))
                out.add((lane//4+8*((i//2)%2), (lane%4)*2+8*(i//4)+i%2))
        want = {(i,j) for i in range(16) for j in range(16)}
        self.assertEqual((q, k, out), (want, want, want))

    def test_trace(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/"trace"
            header = b"wmma 3.125 "+b"1"*32+b" 90 16 64 1 4 1 2 1 0 1 32\n"
            good = header+bytes(32)
            f.write_bytes(good*2)
            self.assertEqual(len(read_trace(f, "wmma", "fp16")), 2)
            for raw in (b"", good[:-1], good.replace(b"wmma", b"ptx"),
                        good.replace(b"3.125", b"nan"), good.replace(b" 16 ", b" 17 ")):
                f.write_bytes(raw)
                with self.assertRaises(ValueError):
                    read_trace(f, "wmma", "fp16")

    def test_allocation(self):
        env = dict(SLURM_JOB_ID="78", SLURM_JOB_NODELIST="g1",
                   SLURM_JOB_PARTITION="test", CUDA_VISIBLE_DEVICES="0")
        with patch.dict(os.environ, env):
            self.assertEqual(allocation()["SLURM_JOB_ID"], "78")
            for k, v in (("SLURM_JOB_NODELIST","PuMa01"), ("SLURM_JOB_ID",""),
                         ("CUDA_VISIBLE_DEVICES","0,1")):
                with patch.dict(os.environ, {k:v}), self.assertRaises(ValueError):
                    allocation()

    def test_bit_mismatch_and_cli_scope(self):
        one = dict(calls=[dict(layout=["a"], sha256="x")], files={"f":"a"},
                   stdout="ok", stderr="a", wall_ms=2, device_ms=4)
        other = dict(one, stderr="b", device_ms=2)
        rows = [dict(wmma=one, ptx=other), dict(ptx=other, wmma=one)]*3
        stats = summarize(rows, True)
        self.assertIsNone(stats["instrumented_wall_ms"])
        self.assertEqual(stats["encoder_cuda_event_ms"]["paired_speedup"], 2)
        attention = summarize(rows, True, attention=True)
        self.assertIsNone(attention["encoder_cuda_event_ms"])
        self.assertEqual(attention["attention_cuda_event_ms"]["paired_speedup"], 2)
        for key in ("layout","sha256"):
            broken = copy.deepcopy(one)
            broken["calls"][0][key] = "changed"
            with self.assertRaises(ValueError):
                compare(one, broken)
        for key in ("files", "stdout"):
            with self.assertRaises(ValueError):
                compare(one, dict(one, **{key:"different"}))
        with self.assertRaises(ValueError):
            summarize(rows[1:], True)


if __name__ == "__main__":
    unittest.main()
