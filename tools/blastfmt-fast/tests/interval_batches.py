"""Regression tests. Run with python3 tests/interval_batches.py target/release/blastfmt-fast."""
import hashlib
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import unittest

BINARY = Path(sys.argv.pop(1)).resolve()
COMMAND = [BINARY, '--program', 'convert2blastmask', '-in_format', 'interval',
           '-masking_algorithm', 'other', '-masking_options', 'test', '-t', '1']


def limit_address_space():
    resource.setrlimit(resource.RLIMIT_AS, (32 << 20, 32 << 20))


class IntervalBatches(unittest.TestCase):
    @unittest.skipUnless(sys.platform == 'linux', 'uses Linux virtual memory limits')
    def test_large_xml_under_memory_cap(self):
        with tempfile.TemporaryDirectory() as d:
            src, dest = Path(d) / 'in', Path(d) / 'out'
            with src.open('wb') as f:
                for i in range(50000):
                    f.write(('>entry%d\n1 - 4\n10 - 30\n439 - 508\n' % i).encode())
            subprocess.run(COMMAND + ['-outfmt', 'maskinfo_xml', '-in', src, '-out', dest],
                           check=True, preexec_fn=limit_address_space)
            digest = hashlib.sha256()
            with dest.open('rb') as f:
                for chunk in iter(lambda: f.read(1 << 20), b''):
                    digest.update(chunk)
            # Pinned output of 3a5f4c0, including its XML header and trailer.
            self.assertEqual(digest.hexdigest(),
                             '35b639bfa8ce185f22450ce989144eb66bb5beb95adac5f9502eb0111aebb1f2')

    def test_skipped_headers_and_separators(self):
        n = 30000
        out = subprocess.check_output(COMMAND + ['-outfmt', 'maskinfo_asn1_text'],
                                      input=b'>empty\n>entry\n3 - 10\n' * n)
        self.assertEqual(out.count(b'      int {'), n)
        self.assertEqual(out.count(b'      },\n      int {'), n - 1)
        self.assertIn(b'id local id 2\n', out)
        self.assertIn(b'id local id 60000\n', out)

    @unittest.skipUnless(Path("/dev/full").exists(), "requires /dev/full")
    def test_invalid_input_precedes_full_sink_with_long_header(self):
        # XML escaping expands the options beyond a 64 KiB staging buffer.
        command = COMMAND.copy()
        command[command.index("test")] = "&" * 15000
        proc = subprocess.run(command + ["-outfmt", "maskinfo_xml", "-out", "/dev/full"],
                              input=b">A\n1-2\nbad\n", capture_output=True)
        self.assertEqual(proc.returncode, 1)
        self.assertIn(b"invalid interval line 3: 'bad'", proc.stderr)

    def test_bad_last_line_leaves_no_entries(self):
        proc = subprocess.run(COMMAND + ['-outfmt', 'maskinfo_xml'],
                              input=b'>entry\n3 - 10\n' * 30000 + b'invalid\n',
                              capture_output=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn(b'invalid interval line 60001', proc.stderr)
        self.assertNotIn(b'<Seq-loc>', proc.stdout)


if __name__ == '__main__':
    unittest.main()
