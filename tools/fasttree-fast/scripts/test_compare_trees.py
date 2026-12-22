"""Parity of the native Newick comparator against the unchanged Python oracle."""
from pathlib import Path
import os
import random
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent


def random_tree(labels, rng):
    """Mix changed order, topology, polytomies, missing values and ties."""
    children = list(labels)
    rng.shuffle(children)
    while len(children) > 1:
        k = rng.randint(2, min(len(children), 5))
        nodes = [children.pop() + rng.choice(("", ":1", ":-2.5e-2")) for _ in range(k)]
        children.insert(rng.randrange(len(children)+1),
                        "(" + ",".join(nodes) + ")" + rng.choice(("", "0.91", "61", "node")))
    return children[0] + ";\n"


class CompareTrees(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.binary = cls.root / "compare-trees"
        subprocess.run([os.environ.get("CC", "cc"), "-std=c11", "-O3", "-Wall", "-Wextra",
                        "-Werror", str(HERE / "compare_trees.c"), "-o", str(cls.binary), "-lm"],
                       check=True)

    def inputs(self, a, b):
        paths = (self.root / "a.nwk", self.root / "b.nwk")
        for path, data in zip(paths, (a, b)):
            path.write_bytes(data.encode())
        return paths

    def parity(self, a, b):
        paths = self.inputs(a, b)
        expected = subprocess.check_output([sys.executable, HERE / "compare_trees.py", *paths])
        actual = subprocess.check_output([self.binary, *paths])
        self.assertEqual(expected, actual, (a, b))

    def test_examples(self):
        for a, b in [
            ("A;", "A"),
            ("(A:1,B:2);", "(B:2,A:1);"),
            ("(x,y);\r\n", "(x,y);\n"),
            ("(('a,b',c)91:2,(d,e)43:1);", "(d,e,(c,'a,b')55:1e-2);"),
            ("(b,(a,c):1e1,d,e);", "((a,d):2,b,c,e);"),
            ("((a,b,c),d,e);", "(d,e,(c,b,a));"),
            ("(((x,z)1:8)2:3,(y,a)3:4);", "(a,(z,x)9:2,y);"),
            ("(z:3,b:5,a:9);", "(b:5,z:2,a:1);"),
            ("((z,y)0.75:0.1,(d,b,a,c)0.99:1);", "((b,d,a,c)0.4:2,(z,y)0.61:4);"),
        ]:
            with self.subTest(a=a, b=b):
                self.parity(a, b)

    def test_random(self):
        rng = random.Random(93285)
        for n in list(range(3, 60)) + [100, 337, 500, 1019]:
            labels = [f"leaf{i}" for i in range(n)]
            with self.subTest(size=n):
                self.parity(random_tree(labels, rng), random_tree(labels, rng))

    def test_reject_ambiguous_pairs(self):
        for b in ["(x,z);", "(x,x);", "(x,y", "(x,y);(x,y);", "(x:,y);",
                  "(x:1e,y);", "", "(x,);", "(x[comment],y);", "('x,y);", "(x,y)\0;"]:
            with self.subTest(b=b):
                p = subprocess.run([self.binary, *self.inputs("(x,y);", b)], capture_output=True)
                self.assertEqual(p.returncode, 2, p)
                self.assertFalse(p.stdout)

    def test_ladder(self):
        # The recursive reference cannot traverse this deeply. Reversing
        # sibling order keeps all n-3 non-trivial unrooted splits.
        n = 20_000
        a = "(" * (n-1) + "0" + "".join(f",{i})" for i in range(1, n)) + ";"
        b = "".join(f"({i}," for i in reversed(range(1, n))) + "0" + ")"*(n-1) + ";"
        output = subprocess.check_output([self.binary, *self.inputs(a, b)])
        self.assertIn(f"rf=0 (of {2*(n-3)} internal splits".encode(), output)


if __name__ == "__main__":
    unittest.main()
