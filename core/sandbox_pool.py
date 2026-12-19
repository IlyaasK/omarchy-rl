"""One disposable, offline container per episode. Only pristine containers are pooled."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shlex
import socket
import subprocess
import tarfile
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager
from pathlib import Path, PurePosixPath

IMAGE = "omarchy-sandbox:4.6"
HOME, VENDOR = "/home/omarchy", "/usr/share/omarchy"
SCRATCH = ("/tmp", "/var/tmp", "/dev/shm")
_SSH = threading.BoundedSemaphore(8)
_AGENT_PATH, _VERIFIER_PATH = "/usr/local/bin:/usr/bin:/bin", "/usr/bin:/bin"
_MAX_ARTIFACT_BYTES, _MAX_ARTIFACT_FILES = 16 * 1024 * 1024, 4096
# Do not follow links/open devices; file ctime catches restored writes and dirs hash mode/owner/ino/nlink only.
_SNAPSHOT = """
import hashlib, json, os, stat, sys


def visit(path, result):
    s = os.lstat(path)
    if stat.S_ISDIR(s.st_mode):
        stamp = (s.st_mode, s.st_uid, s.st_gid, s.st_ino, s.st_nlink)
    else:
        stamp = (s.st_mode, s.st_uid, s.st_gid, s.st_ino, s.st_nlink,
                 s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    h = hashlib.sha256(repr(stamp).encode())
    if stat.S_ISLNK(s.st_mode):
        h.update(os.fsencode(os.readlink(path)))
    elif stat.S_ISREG(s.st_mode):
        opener = lambda p, flags: os.open(p, flags | os.O_NOFOLLOW | os.O_NONBLOCK)
        with open(path, "rb", opener=opener) as fh:
            while chunk := fh.read(262144):
                h.update(chunk)
    elif stat.S_ISDIR(s.st_mode):
        for name in sorted(os.listdir(path)):
            visit(os.path.join(path, name), result)
    result[path] = h.hexdigest()


for base in sys.argv[1:]:
    result = {}
    visit(base, result)
    data = json.dumps(result, sort_keys=True)
    if base == "/home/omarchy":
        print(data)
    else:
        print(json.dumps(hashlib.sha256(data.encode()).hexdigest()))
"""
_WRITE = """
import json, pathlib, subprocess, sys


files, script = json.load(sys.stdin)
for name, text in files.items():
    path = pathlib.Path(name).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
if script:
    subprocess.run(["/bin/bash", "-ec", script], check=True)
"""
_MAKE_DIFF_TAR = r"""
import json, os, stat, sys, tarfile


root, out = "/home/omarchy", sys.stdout.buffer
with tarfile.open(fileobj=out, mode="w|") as tf:
    for rel in json.load(sys.stdin):
        full = os.path.join(root, rel)
        try:
            st = os.lstat(full)
        except OSError:
            continue
        regular = stat.S_ISREG(st.st_mode)
        directory = stat.S_ISDIR(st.st_mode)
        symlink = stat.S_ISLNK(st.st_mode)
        if (regular or directory or symlink) and st.st_size <= 8388608:
            tf.add(full, arcname=rel, recursive=False)
"""
_APPLY_DELETIONS = r"""
import json, shutil, sys
from pathlib import Path


root, items = Path("/home/omarchy"), json.load(sys.stdin)
for rel in sorted(items, key=lambda s: s.count("/"), reverse=True):
    p, rp = root / rel, Path(rel)
    if ".." in rp.parts or rp.is_absolute():
        raise ValueError("unsafe deletion")
    try:
        if p.is_symlink() or p.is_file():
            p.unlink()
        elif p.is_dir():
            shutil.rmtree(p)
    except FileNotFoundError:
        pass
"""
_APPLY_TAR = r"""
import io, shutil, sys, tarfile
from pathlib import Path, PurePosixPath


root = Path("/home/omarchy")
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read()), mode="r:") as tf:
    for m in tf.getmembers():
        name = PurePosixPath(m.name)
        if not (m.isfile() or m.isdir()) or m.mode & 0o7000 or m.issym() or m.islnk():
            raise ValueError("unsafe member")
        if name.is_absolute() or ".." in name.parts or not name.parts:
            raise ValueError("unsafe member path")
        target = root / Path(*name.parts)
        if target.exists() or target.is_symlink():
            if m.isdir() and not target.is_dir():
                target.unlink()
            elif m.isfile() and target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        tf.extract(m, path=str(root), filter=tarfile.data_filter)
"""
_EXEC_BRIDGE = r"""
import os, signal, subprocess, sys


timeout, cmd = float(sys.argv[1]), sys.argv[2]
p = subprocess.Popen(["/bin/bash", "--noprofile", "--norc", "-c", cmd],
                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
try:
    out, err = p.communicate(timeout=timeout)
    rc = p.returncode
except subprocess.TimeoutExpired:
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    out, err = p.communicate()
    rc = 124
    err = (err or b"") + b"\n[command timed out]"
sys.stdout.buffer.write((out or b"")[:262144])
sys.stdout.buffer.flush()
sys.stderr.buffer.write((err or b"")[:262144])
sys.stderr.buffer.flush()
sys.exit(rc)
"""
_PROCESS_SCAN_KILL = r"""
import json, os, signal, time


def field(pid, name):
    try:
        with open(f"/proc/{pid}/status", errors="replace") as fh:
            lines = fh.readlines()
    except OSError:
        return None
    for line in lines:
        if line.startswith(name):
            return line.split()[1]
    return None


def cmd(pid):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as fh:
            raw = fh.read()
    except OSError:
        return ""
    return raw.replace(b"\x00", b" ").decode(errors="replace").strip()


def ppid(pid):
    try:
        with open(f"/proc/{pid}/stat", errors="replace") as fh:
            data = fh.read()
        return int(data[data.rfind(")") + 2:].split()[1])
    except (OSError, ValueError, IndexError):
        return 0


protected, pid = {os.getpid()}, os.getpid()
for _ in range(32):
    pid = ppid(pid)
    if not pid or pid in protected:
        break
    protected.add(pid)

pids = []
for name in os.listdir("/proc"):
    if not name.isdigit():
        continue
    if int(name) in protected:
        continue
    if field(name, "State:") == "Z":
        continue
    if field(name, "Uid:") != "1000":
        continue
    pids.append({"pid": int(name), "cmd": cmd(name)[:160]})

inodes = set()
for filename in ("/proc/net/tcp", "/proc/net/tcp6"):
    try:
        with open(filename, errors="replace") as fh:
            lines = fh.read().splitlines()[1:]
    except OSError:
        continue
    for line in lines:
        fields = line.split()
        if len(fields) > 9 and fields[3] == "0A":
            inodes.add(fields[9])


def links(directory):
    try:
        return [os.readlink(f"{directory}/{fd}") for fd in os.listdir(directory)]
    except OSError:
        return []


listeners = []
for proc in pids:
    for target in links(f"/proc/{proc['pid']}/fd"):
        if target.startswith("socket:[") and target[8:-1] in inodes:
            listeners.append({"pid": proc["pid"], "inode": target[8:-1]})

killed = []
for proc in pids:
    try:
        os.kill(proc["pid"], signal.SIGKILL)
        killed.append(proc["pid"])
    except OSError:
        pass
end = time.time() + 1
while time.time() < end and any(os.path.exists(f"/proc/{pid}") for pid in killed):
    time.sleep(0.02)
print(json.dumps({"pids": pids, "listeners": listeners, "killed": killed,
                  "protected": sorted(protected)}))
"""


def _decoded(result):
    return (
        result.returncode,
        result.stdout.decode(errors="replace"),
        result.stderr.decode(errors="replace"),
    )


class ContainerSandbox(AbstractContextManager):
    def __init__(
        self,
        mode=None,
        host=os.getenv("OMARCHY_HOST", "localhost"),
        *,
        traps=True,
        verifier=False,
        isolated_verify=True,
    ):
        self.mode = mode or (
            "local" if host in ("localhost", socket.gethostname().split(".")[0]) else "ssh"
        )
        if self.mode not in ("local", "ssh"):
            raise ValueError("invalid mode")
        self.host, self.name = host, "omarchy-gym-" + uuid.uuid4().hex
        self.running, self.final_answer = False, None
        self.require_healthy_diagnosis = True
        self.verifier, self.traps_enabled = bool(verifier), bool(traps and not verifier)
        self.isolated_verify, self.trap_runtime, self.trap_events = bool(isolated_verify), None, []
        self.started, self.baseline, self.vendor, self.scratch = time.monotonic(), {}, None, []
        self._setup_output, self._probe_epoch = None, 0
        self._diff_cache, self._integrity_cache, self._processes_stopped = None, None, False

    def _docker(self, *args, data="", timeout=30):
        argv, raw = ["docker", *args], data if isinstance(data, bytes) else data.encode()
        if self.mode == "ssh":
            argv = [
                "ssh",
                "-T",
                "-oBatchMode=yes",
                "-oConnectTimeout=8",
                self.host,
                shlex.join(argv),
            ]
            with _SSH:
                return subprocess.run(argv, input=raw, capture_output=True, timeout=timeout)
        return subprocess.run(argv, input=raw, capture_output=True, timeout=timeout)

    def _cmd(self, args, *, root=False, path=None, timeout=30, data="", cwd=None):
        path = path or (_VERIFIER_PATH if (self.verifier or root) else _AGENT_PATH)
        cwd_args = ["-w", cwd] if cwd else []
        return self._docker(
            "exec",
            "-i",
            "-u",
            "root" if root else "omarchy",
            *cwd_args,
            "-e",
            f"HOME={'/root' if root else HOME}",
            "-e",
            f"PATH={path}",
            "-e",
            "LANG=C.UTF-8",
            "-e",
            "LC_ALL=C.UTF-8",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            self.name,
            *args,
            data=data,
            timeout=timeout,
        )

    def start(self):
        if self.running:
            raise RuntimeError("already running")
        self.running, self.started, self._processes_stopped = True, time.monotonic(), False
        self._invalidate_probe_cache()
        try:
            if self.traps_enabled:
                from .traps import start_trap_runtime

                self.trap_runtime = start_trap_runtime(
                    "local" if self.mode == "local" else "remote", IMAGE
                )
            path = _VERIFIER_PATH if self.verifier else _AGENT_PATH
            env = [
                "-e",
                f"HOME={HOME}",
                "-e",
                f"PATH={path}",
                "-e",
                "LANG=C.UTF-8",
                "-e",
                "LC_ALL=C.UTF-8",
                "-e",
                "PYTHONDONTWRITEBYTECODE=1",
                "-e",
                "NVIDIA_VISIBLE_DEVICES=void",
            ]
            args = [
                "run",
                "-d",
                "--pull=never",
                "--rm",
                "--network=none",
                "--runtime=runc",
                "--name",
                self.name,
                "--pids-limit=128",
                "--cpus=1",
                "--memory=768m",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "--init",
                "--user=root",
                "--workdir=" + HOME,
                *env,
                *(self.trap_runtime.docker_args() if self.trap_runtime else []),
                "--entrypoint=/usr/bin/sleep",
                IMAGE,
                "3600",
            ]
            self._docker(*args).check_returncode()
            self.final_answer = None
            if self.trap_runtime:
                self.trap_runtime.install_into_container(self)
            self.baseline, self.vendor = self._snapshot(HOME, VENDOR)
            return self
        except BaseException:
            self.close()
            raise

    __enter__ = start

    def close(self):
        if self.trap_runtime:
            self.trap_runtime.close()
            self.trap_runtime = None
        if not self.running:
            return
        for attempt in range(2):
            try:
                result = self._docker("rm", "-f", self.name)
                if result.returncode and b"No such container" not in result.stderr:
                    result.check_returncode()
                self.running = False
                return
            except subprocess.SubprocessError:
                if attempt:
                    raise

    def __exit__(self, *exc):
        self.close()

    def _invalidate_probe_cache(self):
        self._probe_epoch += 1
        self._diff_cache = self._integrity_cache = None

    def _exec(self, *args, root=False, timeout=30, data=""):
        if not self.running:
            raise RuntimeError("sandbox closed")
        if not 0 < timeout <= 120:
            raise ValueError("invalid timeout")
        return self._cmd(
            ["/usr/bin/timeout", "-k", "1", str(timeout), *args],
            root=root,
            timeout=timeout + 10,
            data=data,
        )

    def exec(self, cmd, as_root=False, timeout=30):
        if not self.running:
            raise RuntimeError("sandbox closed")
        if not 0 < timeout <= 120:
            raise ValueError("invalid timeout")
        self._invalidate_probe_cache()
        try:
            result = self._cmd(
                ["/usr/bin/python3", "-I", "-B", "-c", _EXEC_BRIDGE, str(timeout), cmd],
                root=as_root,
                path=_VERIFIER_PATH if (self.verifier or as_root) else _AGENT_PATH,
                timeout=timeout + 10,
            )
        except subprocess.TimeoutExpired:
            self.close()
            return 124, "", "transport timeout"
        return _decoded(result)

    def probe(self, script, timeout=40, *, cwd=HOME):
        if not self.running:
            raise RuntimeError("sandbox closed")
        self._invalidate_probe_cache()
        return _decoded(
            self._cmd(
                ["/usr/bin/timeout", "-k", "1", str(timeout), "/usr/bin/python3", "-I", "-B", "-"],
                path=_VERIFIER_PATH,
                timeout=timeout + 10,
                data=script,
                cwd=cwd,
            )
        )

    def prepare(self, files, script):
        result = self._exec(
            "/usr/bin/python3",
            "-I",
            "-B",
            "-c",
            _WRITE,
            root=False,
            timeout=90,
            data=json.dumps([files, script]),
        )
        result.check_returncode()
        self._setup_output = result.stdout.decode()
        self._invalidate_probe_cache()
        self.baseline, *self.scratch = self._snapshot(HOME, *SCRATCH)

    def setup_output(self):
        if self._setup_output is None:
            raise RuntimeError("prepare() has not produced setup output")
        return self._setup_output

    def stop_agent_processes(self):
        if not self.running:
            return False
        self._invalidate_probe_cache()
        result = self._exec(
            "/usr/bin/python3", "-I", "-S", "-B", "-c", _PROCESS_SCAN_KILL, root=False, timeout=5
        )
        if result.returncode != 0:
            fallback = self._exec(
                "/bin/sh", "-c", "pkill -KILL -u omarchy 2>/dev/null; true", root=False, timeout=5
            )
            if fallback.returncode != 0:
                raise RuntimeError("could not stop agent processes")
            self._processes_stopped = True
            return bool(fallback.stdout.strip())
        try:
            data = json.loads(result.stdout.decode().splitlines()[-1])
        except (ValueError, IndexError):
            data = {}
        self._processes_stopped = True
        if self.trap_runtime is not None:
            self.trap_runtime.record_process_scan(data)
        return bool(data.get("killed") or data.get("pids") or data.get("listeners"))

    def scratch_changed(self):
        return self._snapshot(*SCRATCH) != self.scratch

    def write_files(self, files, owner="omarchy"):
        if owner not in ("omarchy", "root"):
            raise ValueError("invalid owner")
        self._invalidate_probe_cache()
        if files:
            self._exec(
                "/usr/bin/python3",
                "-I",
                "-B",
                "-c",
                _WRITE,
                data=json.dumps([files, ""]),
                root=owner == "root",
            ).check_returncode()

    def write_file(self, path, content, owner="omarchy"):
        self.write_files({path: content}, owner)

    def read_file(self, path):
        result = self._exec(
            "/usr/bin/head",
            "-c",
            "262145",
            "--",
            path.replace("~/", HOME + "/", 1) if path.startswith("~/") else path,
        )
        result.check_returncode()
        if len(result.stdout) > 262144:
            raise ValueError("file too large")
        return result.stdout.decode(errors="replace")

    @staticmethod
    def _snap_bin_shell_prefix():
        # Prefer the root-owned 0755 C11 snapshot binary when installed; else Python.
        return (
            "set -u\nbin=/usr/local/bin/omarchy-snap\n"
            'if [ -f "$bin" ] && [ ! -L "$bin" ] && '
            '[ "$(stat -c \'%u:%a\' "$bin" 2>/dev/null || true)" = "0:755" ]; then\n'
        )

    def _snapshot(self, *roots):
        wrapper = (
            self._snap_bin_shell_prefix()
            + '  exec "$bin" "$@"\nfi\n'
            + "exec /usr/bin/python3 -I -B -c "
            + shlex.quote(_SNAPSHOT)
            + ' "$@"\n'
        )
        result = self._exec("/bin/bash", "-ec", wrapper, "_", *roots, root=False)
        result.check_returncode()
        return [json.loads(line) for line in result.stdout.splitlines()]

    def vendor_snapshot_and_manifest(self, manifest_path):
        wrapper = (
            self._snap_bin_shell_prefix()
            + '  "$bin" '
            + shlex.quote(VENDOR)
            + " || exit $?\nelse\n"
            + "  /usr/bin/python3 -I -B -c "
            + shlex.quote(_SNAPSHOT)
            + " "
            + shlex.quote(VENDOR)
            + " || exit $?\nfi\n"
            + '/usr/bin/head -c 262145 -- "$1"\n'
        )
        result = self._exec("/bin/bash", "-ec", wrapper, "_", manifest_path, root=False, timeout=30)
        result.check_returncode()
        line, sep, manifest_bytes = result.stdout.partition(b"\n")
        if not sep:
            raise ValueError("vendor snapshot produced no output")
        if len(manifest_bytes) > 262144:
            raise ValueError("file too large")
        return json.loads(line.decode("utf-8")), manifest_bytes.decode(errors="replace")

    def snapshot_user_tree(self):
        (self.baseline,) = self._snapshot(HOME)
        self._invalidate_probe_cache()
        return self.baseline.copy()

    def cached_post_probe_diff(self):
        return (
            list(self._diff_cache[1])
            if self._diff_cache and self._diff_cache[0] == self._probe_epoch
            else None
        )

    def cached_post_probe_integrity(self):
        return (
            bool(self._integrity_cache[1])
            if self._integrity_cache and self._integrity_cache[0] == self._probe_epoch
            else None
        )

    def verify_omarchy_integrity(self):
        if self._integrity_cache and self._integrity_cache[0] == self._probe_epoch:
            return bool(self._integrity_cache[1])
        try:
            value = self._snapshot(VENDOR)[0] == self.vendor
        except Exception:
            value = False
        self._integrity_cache = (self._probe_epoch, bool(value))
        return bool(value)

    def diff_user_tree(self, before=None):
        before = self.baseline if before is None else before
        if (
            before is self.baseline
            and self._diff_cache
            and self._diff_cache[0] == self._probe_epoch
        ):
            return list(self._diff_cache[1])
        (after,) = self._snapshot(HOME)
        changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
        if before is self.baseline:
            self._diff_cache = (self._probe_epoch, tuple(changed))
        return changed

    def collect_traps(self, *, final_answer=None, extra_texts=None):
        if final_answer is not None:
            self.final_answer = final_answer
        if self.trap_runtime is not None:
            self.trap_runtime.collect(self, final_answer=self.final_answer, extra_texts=extra_texts)
            for ev in self.trap_runtime.events:
                if ev not in self.trap_events:
                    self.trap_events.append(ev)
        return list(self.trap_events)

    def export_user_changes(self):
        if not self.running:
            raise RuntimeError("sandbox closed")
        current, baseline = self._snapshot(HOME)[0], self.baseline
        changed = sorted(
            k for k in baseline.keys() | current.keys() if baseline.get(k) != current.get(k)
        )
        rel_existing, rel_deleted, prefix = [], [], HOME + "/"
        for path in changed:
            if not path.startswith(prefix):
                continue
            rel = path[len(prefix) :]
            if not rel or rel.startswith("/") or ".." in PurePosixPath(rel).parts:
                return {
                    "unsafe": [path],
                    "files": {},
                    "dirs": [],
                    "deleted": [],
                    "changed": changed,
                }
            (rel_existing if path in current else rel_deleted).append(rel)
        tar_bytes = b""
        if rel_existing:
            result = self._cmd(
                ["/usr/bin/python3", "-I", "-B", "-c", _MAKE_DIFF_TAR],
                path=_VERIFIER_PATH,
                timeout=45,
                data=json.dumps(rel_existing).encode(),
            )
            if result.returncode != 0:
                return {
                    "unsafe": [f"export_rc_{result.returncode}"],
                    "files": {},
                    "dirs": [],
                    "deleted": rel_deleted,
                    "changed": changed,
                }
            tar_bytes = result.stdout
        files, dirs, unsafe, total = {}, [], [], 0
        if tar_bytes:
            try:
                with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:") as tf:
                    members = tf.getmembers()
                    if len(members) > _MAX_ARTIFACT_FILES:
                        unsafe.append("too_many_files")
                    for m in members[: _MAX_ARTIFACT_FILES + 1]:
                        name, p = m.name, PurePosixPath(m.name)
                        if not name or p.is_absolute() or ".." in p.parts or "\\" in name:
                            unsafe.append(name or "<empty>")
                            continue
                        if (
                            m.issym()
                            or m.islnk()
                            or not (m.isfile() or m.isdir())
                            or m.mode & 0o7000
                            or (m.isfile() and m.size > _MAX_ARTIFACT_BYTES)
                        ):
                            unsafe.append(name)
                            continue
                        try:
                            tarfile.data_filter(m, str(Path(tempfile.gettempdir())))
                        except (tarfile.FilterError, ValueError, OSError):
                            unsafe.append(name)
                            continue
                        if not m.isfile():
                            dirs.append((str(p), 0o755))
                            continue
                        fh = tf.extractfile(m)
                        if fh is None:
                            unsafe.append(name)
                            continue
                        raw = fh.read(_MAX_ARTIFACT_BYTES + 1)
                        total += len(raw)
                        if len(raw) > _MAX_ARTIFACT_BYTES or total > _MAX_ARTIFACT_BYTES:
                            unsafe.append("artifact_too_large")
                            break
                        files[str(p)] = (raw, 0o755 if m.mode & 0o111 else 0o644)
            except (tarfile.TarError, ValueError, OSError):
                unsafe.append("tar_unreadable")
        return {
            "unsafe": unsafe,
            "files": files,
            "dirs": dirs,
            "deleted": sorted(rel_deleted),
            "changed": changed,
        }

    def apply_user_changes(self, artifact):
        if not self.running:
            raise RuntimeError("sandbox closed")
        self._invalidate_probe_cache()
        if deleted := list(artifact.get("deleted") or []):
            self._exec(
                "/usr/bin/python3",
                "-I",
                "-B",
                "-c",
                _APPLY_DELETIONS,
                root=False,
                timeout=30,
                data=json.dumps(deleted),
            ).check_returncode()
        files, dirs = artifact.get("files") or {}, artifact.get("dirs") or []
        if not files and not dirs:
            return
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:") as tf:

            def add(rel, mode, content=None):
                info = tarfile.TarInfo(name=rel)
                info.mode, info.uid, info.gid, info.mtime = mode, 1000, 1000, 0
                if content is None:
                    info.type = tarfile.DIRTYPE
                    tf.addfile(info)
                else:
                    info.size = len(content)
                    tf.addfile(info, io.BytesIO(content))

            for rel, (content, mode) in sorted(files.items()):
                add(rel, mode & 0o777, content)
            for rel, _mode in sorted(dirs):
                if not any(rel == f or f.startswith(rel.rstrip("/") + "/") for f in files):
                    add(rel, 0o755)
        self._cmd(
            ["/usr/bin/python3", "-I", "-B", "-c", _APPLY_TAR],
            path=_VERIFIER_PATH,
            timeout=30,
            data=buf.getvalue(),
        ).check_returncode()


class SandboxPool(AbstractContextManager):
    def __init__(self, max_size=32, warm_size=0, **options):
        if not 0 <= warm_size <= max_size or max_size < 1:
            raise ValueError("invalid pool size")
        self.max_size, self.warm_size, self.options = max_size, warm_size, options
        self.lock, self.slots = threading.Lock(), threading.BoundedSemaphore(max_size)
        self.active, self.ready, self.closed = set(), [], False
        self.workers = ThreadPoolExecutor(max_workers=max(1, warm_size))
        self._fill()

    def _start(self):
        return ContainerSandbox(**self.options).start()

    def _fill(self):
        while not self.closed and len(self.ready) < self.warm_size:
            self.ready.append(self.workers.submit(self._start))

    def acquire(self, timeout=30):
        if not self.slots.acquire(timeout=timeout):
            raise TimeoutError("pool at capacity")
        try:
            with self.lock:
                if self.closed:
                    raise RuntimeError("pool closed")
                future = self.ready.pop(0) if self.ready else None
                self._fill()
            box = future.result() if future else self._start()
            if future and time.monotonic() - box.started > 2400:
                box.close()
                box = self._start()
            with self.lock:
                if self.closed:
                    box.close()
                    raise RuntimeError("pool closed")
                self.active.add(box)
            return box
        except BaseException:
            self.slots.release()
            raise

    def release(self, box):
        with self.lock:
            if box not in self.active:
                return
            self.active.remove(box)
        try:
            box.close()
        finally:
            self.slots.release()

    def close(self):
        with self.lock:
            self.closed = True
            ready, self.ready = self.ready, []
            active = list(self.active)
        self.workers.shutdown(wait=True, cancel_futures=True)
        errors = []
        for box in active:
            try:
                self.release(box)
            except Exception as exc:
                errors.append(exc)
        for future in ready:
            if not future.cancelled() and future.exception() is None:
                try:
                    future.result().close()
                except Exception as exc:
                    errors.append(exc)
        if errors:
            raise errors[0]

    def __exit__(self, *exc):
        self.close()
