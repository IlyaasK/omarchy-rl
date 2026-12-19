"""C11 omarchy-snap must match core.sandbox_pool._SNAPSHOT bit-for-bit."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.sandbox_pool import _SNAPSHOT  # noqa: E402


def _compiler_or_skip():
    if (
        not shutil.which("gcc")
        or not shutil.which("make")
        or not Path("/usr/include/openssl/evp.h").exists()
    ):
        pytest.skip("gcc/make/OpenSSL headers unavailable")


def test_c11_snapshot_matches_python_digest(tmp_path):
    _compiler_or_skip()
    base = (
        Path("/var/tmp")
        if Path("/var/tmp").is_dir() and os.access("/var/tmp", os.W_OK)
        else tmp_path
    )
    with tempfile.TemporaryDirectory(prefix="omarchy-snap-test-", dir=str(base)) as td:
        work = Path(td)
        binary, env = work / "omarchy-snap", dict(os.environ, TMPDIR=str(work))
        subprocess.run(
            ["make", "-C", str(ROOT / "tools"), f"OUT={binary}"],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        assert binary.is_file()
        tree = work / "tree"
        (tree / "sub" / "deeper").mkdir(parents=True)
        (tree / "empty").mkdir()
        (tree / "a.txt").write_text("hello\n")
        os.chmod(tree / "a.txt", 0o755)
        (tree / "big.bin").write_bytes(b"x" * 300_000)
        (tree / "sub" / "deeper" / "b.txt").write_text("world\n")
        (tree / "café.txt").write_text("unicode\n")
        (tree / 'quote"back\\slash.txt').write_text("escaped\n")
        os.symlink("a.txt", tree / "relative-link")
        os.symlink("/etc/hostname", tree / "absolute-link")

        def compare(roots):
            py = subprocess.check_output(
                [sys.executable, "-I", "-B", "-c", _SNAPSHOT, *roots], text=True, env=env
            ).splitlines()
            cc = subprocess.check_output([str(binary), *roots], text=True, env=env).splitlines()
            assert len(py) == len(cc) == len(roots)
            return [json.loads(line) for line in py], [json.loads(line) for line in cc]

        py0, cc0 = compare([str(tree)])
        assert cc0 == py0
        tree2 = work / "tree2"
        tree2.mkdir()
        (tree2 / "z").write_text("z")
        py, cc = compare([str(tree), str(tree2)])
        assert cc == py
        (tree / "a.txt").write_text("changed\n")
        py_changed, cc_changed = compare([str(tree)])
        assert cc_changed == py_changed and cc_changed[0] != cc0[0]
