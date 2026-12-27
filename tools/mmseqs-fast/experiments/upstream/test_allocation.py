"""Simulate scheduler evidence with python3 -B test_allocation.py."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from allocation import allocation

SLURM = dict(SLURM_JOB_ID="8431", SLURM_JOB_NUM_NODES="1", SLURM_NTASKS="1",
             SLURM_CPUS_PER_TASK="8", SLURM_JOB_NODELIST="node07")


class Allocations(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.hostfile = self.root / "pe_hosts"
        self.hostfile.write_text("node07 8 cpu.q@node07 UNDEFINED\n")
        self.sge = dict(JOB_ID="976", NSLOTS="8", PE_HOSTFILE=str(self.hostfile))

    def test_explicit_local_only(self):
        record = allocation({}, "node07", 8, 8, 8)
        self.assertEqual(record["scheduler"], "local")
        self.assertIsNone(record["job_id"])
        for env, local in [({}, None), ({}, 4), (SLURM, 8), (self.sge, 8),
                           ({"SLURM_JOB_ID": "7"}, 8), ({"JOB_ID": "7"}, 8),
                           ({"PBS_JOBID": "7"}, 8)]:
            with self.subTest(env=env, local=local), self.assertRaises(ValueError):
                allocation(env, "node07", 8, 8, local)

    def test_reserved(self):
        for env, host, local in [({}, "ReSeRvEd-01", 8), (SLURM, "reserved", None),
                                 (dict(SLURM, SLURM_JOB_PARTITION="RESERVED"), "node07", None),
                                 (dict(self.sge, QUEUE="reserved.q"), "node07", None)]:
            with self.subTest(env=env), self.assertRaisesRegex(ValueError, "excluded"):
                allocation(dict(env, EXCLUDE_HOST="reserved"), host, 8, 8, local)

    def test_conflicts_and_affinity(self):
        with self.assertRaisesRegex(ValueError, "mixed"):
            allocation({**self.sge, **SLURM}, "node07", 8, 8)
        for env in [self.sge, SLURM]:
            for affinity, n in [(4, 8), (8, 0), (16, 4), (16, 16)]:
                with self.subTest(env=env, n=n), self.assertRaises(ValueError):
                    allocation(env, "node07", affinity, n)

    def test_slurm_array_preserves_assigned_job_id(self):
        env = dict(SLURM, SLURM_NNODES="1", SLURM_TASKS_PER_NODE="1(x1)",
                   SLURM_ARRAY_JOB_ID="8429", SLURM_ARRAY_TASK_ID="0")
        rec = allocation(env, "node07.local", 16, 8)
        self.assertEqual((rec["scheduler"], rec["job_id"], rec["array_job_id"],
                          rec["array_task_id"]), ("slurm", "8431", "8429", "0"))

    def test_slurm_missing_evidence(self):
        for key in SLURM:
            env = SLURM.copy()
            del env[key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                allocation(env, "node07", 8, 8)

    def test_slurm_contradictions(self):
        changes = dict(SLURM_JOBID="999", SLURM_NNODES="2", SLURM_JOB_NUM_NODES="3",
                       SLURM_NTASKS="2", SLURM_ARRAY_TASK_ID="3", SLURM_ARRAY_JOB_ID="3",
                       SLURM_STEP_NUM_TASKS="2", SLURM_JOB_NODELIST="node[07-08]",
                       SLURM_NODELIST="node08", SLURM_CPUS_ON_NODE="4", PMI_SIZE="2")
        for key, value in changes.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                allocation({**SLURM, key: value}, "node07", 8, 8)

    def test_sge_slots_and_array(self):
        self.hostfile.write_text("node07.local 4 q1@node07 0\nnode07.local 4 q2@node07 1\n")
        rec = allocation(dict(self.sge, SGE_TASK_ID="undefined"), "node07", 8, 8)
        self.assertEqual((rec["scheduler"], rec["job_id"], rec["threads"],
                          rec["array_task_id"]), ("sge", "976", 8, None))
        arr = allocation(dict(self.sge, SGE_TASK_ID="4"), "node07", 8, 8)
        self.assertEqual((arr["array_job_id"], arr["array_task_id"]), ("976", "4"))

    def test_sge_invalid_evidence(self):
        for key in self.sge:
            env = self.sge.copy()
            del env[key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                allocation(env, "node07", 8, 8)
        for line in ["", "node07", "node07 1", "node07 -8", "node07 4\nnode08 4",
                     "node07 8 q@reserved", "node07 8\nnode07 8", "node07.remote 8"]:
            self.hostfile.write_text(line)
            with self.subTest(line=line), self.assertRaises(ValueError):
                allocation(dict(self.sge, EXCLUDE_HOST="reserved"), "node07.local", 8, 8)

    def test_cli_writes_only_fresh_valid_records(self):
        path = self.root / "allocation.json"
        cmd = [sys.executable, "-B", str(Path(__file__).with_name("allocation.py")),
               "--expect", "1", "--out", str(path)]
        self.assertEqual(subprocess.run(cmd, env={}, capture_output=True).returncode, 2)
        self.assertFalse(path.exists())
        cmd.extend(["--local", "1"])
        subprocess.run(cmd, env={}, capture_output=True, check=True)
        self.assertEqual(json.loads(path.read_text())["threads"], 1)
        self.assertEqual(subprocess.run(cmd, env={}, capture_output=True).returncode, 2)


if __name__ == "__main__":
    unittest.main()
