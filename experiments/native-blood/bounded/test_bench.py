"""Small checks for independent output bytes and negative paths."""
from pathlib import Path
import tempfile
import unittest

from bench import expected, compare, edges, invoke


class Oracle(unittest.TestCase):
    def test_offsets(self):
        raw=b'>x summary\nA>B\r\nQ\n>z\n'
        self.assertEqual(expected(raw,True),b'x 5 11 18\nz 0 21 21\n')
        self.assertEqual(expected(raw,False),b'5 11 18\n0 21 21\n')
        self.assertEqual(expected(b'>x\tfoo\n>\xff',True),b'x 0 7 7\n\xff 0 9 9\n')
        self.assertEqual(expected(b'a>b\n\n',True),b'')

    def test_binary_differences(self):
        for other in (b'a',b'ab',b'a\r\n',b'a\n\x00'):
            with self.assertRaises(ValueError):
                compare(b'a\n',other)
        self.assertEqual(len(list(edges())),128)

    def test_reject_process_failure_and_stderr(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'out'
            for command in (['/bin/false'],['/bin/sh','-c','echo warning >&2']):
                with self.assertRaises(RuntimeError):
                    invoke(command,'input',out)


if __name__=='__main__':
    unittest.main()
