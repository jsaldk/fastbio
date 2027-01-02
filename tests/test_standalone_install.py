"""Offline release installer tests. Run with python3 -m unittest discover -s tests."""
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import tarfile
import tempfile
import unittest

INSTALLER = Path(__file__).resolve().parents[1] / "install.sh"
ASSET = "mmseqs-fast-linux-x86_64"


@unittest.skipUnless(platform.system() == "Linux" and platform.machine() == "x86_64",
                     "standalone release target is Linux x86_64")
class StandaloneInstall(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.prefix = self.root / "install path"
        self.manifest = self.root / "SHA256SUMS"
        self.data = Path("/bin/true").read_bytes()
        self.asset = self.root / ASSET
        self.asset.write_bytes(self.data)
        self.entry = hashlib.sha256(self.data).hexdigest() + "  " + ASSET + "\n"
        self.manifest.write_text(self.entry)
        # Intercept both download paths and prevent any real source build.
        for name, script in {
            "curl": """set -eu
while [[ "$1" != https://* ]]; do shift; done
echo "$1" >> requests
if [[ "$1" == https://api.github.com/*/releases/tags/v1 ]]; then
    echo '{"assets":[{"name":"SHA256SUMS","url":"https://mock/SHA256SUMS"},
                    {"name":"mmseqs-fast-linux-x86_64","url":"https://mock/mmseqs-fast-linux-x86_64"}]}'
else
    cp "${1##*/}" "$3"
fi
""",
            "git": "touch unexpected-source; exit 1",
        }.items():
            path = self.root / name
            path.write_text("#!/bin/bash\n" + script + "\n")
            path.chmod(0o755)

    def install(self, *args, token="", success=True):
        env = dict(os.environ, PATH=f"{self.root}:{os.environ['PATH']}",
                   GH_TOKEN="", GITHUB_TOKEN=token, FASTBIO_REPO="jsaldk/fastbio")
        result = subprocess.run(["bash", INSTALLER, "--prefix", self.prefix, *args],
                                env=env, cwd=self.root, capture_output=True, text=True)
        self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)
        self.assertFalse((self.root / "unexpected-source").exists())

    def test_all_tools_and_executable_names(self):
        names = subprocess.check_output(["bash", INSTALLER, "--list-all"], text=True).splitlines()
        with self.manifest.open("w") as manifest:
            for name in names:
                asset = name + "-linux-x86_64"
                (self.root / asset).write_bytes(self.data)
                manifest.write(self.entry.replace(ASSET, asset))
        self.install("--standalone", "all")
        self.assertEqual([p.name for p in self.prefix.iterdir()], ["bin"])
        binaries = list((self.prefix / "bin").iterdir())
        expected = set(names) - {"dssp-fast"} | {"mkdssp-fast"}
        self.assertEqual({p.name for p in binaries}, expected)
        for binary in binaries:
            self.assertTrue(os.access(binary, os.X_OK) and not binary.is_symlink())
            self.assertEqual(binary.read_bytes(), self.data)
        self.assertEqual((self.root / "requests").read_text().count("SHA256SUMS"), 1)

    def test_authenticated_tag(self):
        self.install("--standalone", "--version", "v1", "mmseqs", token="test")
        self.assertEqual((self.prefix / "bin/mmseqs-fast").read_bytes(), self.data)

    def test_failures_preserve_existing_executable(self):
        binary = self.prefix / "bin/mmseqs-fast"
        binary.parent.mkdir(parents=True)
        binary.write_bytes(b"old")
        for manifest, payload in [
            (None, self.data), ("", self.data), (self.entry * 2, self.data),
            (self.entry, None), (self.entry, b"tampered"),
            (hashlib.sha256(b"text").hexdigest() + "  " + ASSET, b"text"),
        ]:
            for path, data in [(self.manifest, manifest), (self.asset, payload)]:
                if data is None:
                    path.unlink(missing_ok=True)
                elif isinstance(data, str):
                    path.write_text(data)
                else:
                    path.write_bytes(data)
            self.install("--standalone", "mmseqs", success=False)
            self.assertEqual(binary.read_bytes(), b"old")

    def test_unsupported_options_and_platform(self):
        for flag in ("--source", "--cpu-only"):
            self.install("--standalone", flag, "mmseqs", success=False)
        uname = self.root / "uname"
        uname.write_text("#!/bin/bash\necho unsupported\n")
        uname.chmod(0o755)
        self.install("--standalone", "mmseqs", success=False)
        self.assertFalse((self.root / "requests").exists())

    def test_default_tarball_still_installs_wrappers_and_libs(self):
        with tarfile.open(self.root / (ASSET + ".tar.gz"), "w:gz") as archive:
            for path in ["bin/mmseqs-fast", "lib/test.so", "wrappers/mmseqs"]:
                archive.add(self.asset, arcname=path)
        self.install("mmseqs")
        self.assertTrue((self.prefix / "lib/test.so").is_symlink())
        self.assertTrue((self.prefix / "bin/mmseqs").exists())
