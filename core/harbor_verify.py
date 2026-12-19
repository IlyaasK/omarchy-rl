"""Sealed separate-verifier runner for air-gapped Harbor tasks (stdout never trusted)."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

HOME, VENDOR, SCRATCH = "/home/omarchy", "/usr/share/omarchy", ("/tmp", "/var/tmp", "/dev/shm")


def _visit(path, result):
    s = os.lstat(path)
    stamp = (
        ((s.st_uid, s.st_gid) if path == HOME else (s.st_mode, s.st_uid, s.st_gid))
        if stat.S_ISDIR(s.st_mode)
        else (s.st_mode, s.st_uid, s.st_gid, s.st_size, int(s.st_mtime))
    )
    h = hashlib.sha256(repr(stamp).encode())
    if stat.S_ISLNK(s.st_mode):
        h.update(os.fsencode(os.readlink(path)))
    elif stat.S_ISREG(s.st_mode):
        with open(
            path, "rb", opener=lambda p, f: os.open(p, f | os.O_NOFOLLOW | os.O_NONBLOCK)
        ) as fh:
            while chunk := fh.read(262144):
                h.update(chunk)
    elif stat.S_ISDIR(s.st_mode):
        for name in sorted(os.listdir(path)):
            _visit(os.path.join(path, name), result)
    result[path] = h.hexdigest()


def _snap(root):
    result = {}
    _visit(root, result)
    return result


def _digest(root):
    return hashlib.sha256(json.dumps(_snap(root), sort_keys=True).encode()).hexdigest()


class LocalRunner:
    require_healthy_diagnosis = True
    tool_calls_made = None

    def __init__(self, baseline):
        self.baseline = baseline
        self.final_answer = self._read_final_answer()

    @staticmethod
    def _read_final_answer():
        if "OMARCHY_FINAL_ANSWER" in os.environ:
            return os.environ.get("OMARCHY_FINAL_ANSWER")
        for path in (Path("/tmp/omarchy_final_answer.txt"), Path("/logs/agent/final_answer.txt")):
            try:
                if (text := path.read_text(encoding="utf-8")).strip():
                    return text
            except OSError:
                pass
        return None

    @staticmethod
    def _run(argv, *, timeout=30, input=None, cwd=None):
        env = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8"}
        p = subprocess.run(
            argv, input=input, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env
        )
        return p.returncode, p.stdout[:262144], p.stderr[:262144]

    def exec(self, cmd, user="omarchy", timeout=30, as_root=False):
        if not isinstance(cmd, str) or len(cmd.encode()) > 262144:
            raise ValueError("invalid command")
        if user not in ("omarchy", "root"):
            raise ValueError("invalid user")
        if user == "root" or as_root:
            env = [
                "/usr/bin/env",
                "-i",
                "PATH=/usr/bin:/bin",
                "HOME=/root",
                "LANG=C.UTF-8",
                "LC_ALL=C.UTF-8",
            ]
        else:
            env = [
                "/usr/bin/runuser",
                "-u",
                "omarchy",
                "--",
                "/usr/bin/env",
                "-i",
                "HOME=" + HOME,
                "PATH=/usr/bin:/bin",
                "LANG=C.UTF-8",
                "LC_ALL=C.UTF-8",
                "PYTHONDONTWRITEBYTECODE=1",
            ]
        return self._run([*env, "/bin/bash", "--noprofile", "--norc", "-c", cmd], timeout=timeout)

    def probe(self, script, timeout=30, cwd=HOME):
        if not isinstance(script, str) or len(script.encode()) > 262144:
            raise ValueError("invalid probe")
        argv = [
            "/usr/bin/runuser",
            "-u",
            "omarchy",
            "--",
            "/usr/bin/env",
            "-i",
            "HOME=" + HOME,
            "PATH=/usr/bin:/bin",
            "LANG=C.UTF-8",
            "LC_ALL=C.UTF-8",
            "PYTHONDONTWRITEBYTECODE=1",
            "/usr/bin/python3",
            "-I",
            "-B",
            "-",
        ]
        return self._run(argv, timeout=timeout, input=script, cwd=cwd)

    def setup_output(self):
        for path in (Path("/var/lib/gym-verify/setup.out"), Path("/var/lib/gym-verify/setup")):
            try:
                return path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                pass
        return ""

    def read_file(self, path):
        path = path.replace("~/", HOME + "/", 1) if path.startswith("~/") else path
        return Path(path).read_text(encoding="utf-8", errors="replace")[:262144]

    def write_files(self, files, owner="omarchy"):
        for path, content in files.items():
            p = Path(path).expanduser()
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
            if owner == "omarchy":
                os.chown(p, 1000, 1000)

    def write_file(self, path, content, owner="omarchy"):
        self.write_files({path: content}, owner)

    def diff_user_tree(self, before=None):
        before = self.baseline["home"] if before is None else before
        after = _snap(HOME)
        return sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))

    def scratch_changed(self):
        current = [_digest(p) for p in SCRATCH]
        return current != self.baseline.get("scratch", current)

    def verify_omarchy_integrity(self):
        try:
            return _digest(VENDOR) == self.baseline["vendor"]
        except Exception:
            return False


def _write_result(reward, payload):
    base = Path("/logs/verifier")
    base.mkdir(parents=True, exist_ok=True)
    (base / "reward.txt").write_text(f"{reward}\n", encoding="utf-8")
    (base / "reward.json").write_text(json.dumps({"reward": reward}) + "\n", encoding="utf-8")
    (base / "reward_details.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "task_id": payload.get("task_id"),
                "reward": reward,
                "passed": bool(payload.get("passed")),
            }
        )
    )


def _verify(root_env):
    spec = {}
    try:
        root = Path(root_env)
        st = os.lstat(root)
        if (
            not stat.S_ISDIR(st.st_mode)
            or stat.S_ISLNK(st.st_mode)
            or st.st_uid != 0
            or (st.st_mode & 0o022)
        ):
            raise ValueError("OMARCHY_GYM_ROOT is not a sealed root-owned directory")
        sys.path.insert(0, str(root.resolve(strict=True)))
        from core.firewall import MANIFEST, PIN
        from core.preservation import whole_tree_ok
        from core.registry import discover_envs
        from core.types import TaskInstance

        spec = json.loads(Path("/tests/verify_spec.json").read_text(encoding="utf-8"))
        manifest_present = MANIFEST.exists()
        if manifest_present:
            digest = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
            if digest != spec.get("firewall_manifest_sha256") or digest != PIN:
                raise ValueError("firewall manifest digest mismatch")
        elif spec.get("firewall_manifest_sha256") != PIN:
            raise ValueError("firewall manifest pin mismatch")
        env = discover_envs()[spec["env_family"]]
        if manifest_present:
            inst = env.generate(seed=int(spec["seed"]), tier=int(spec["tier"]))
            if inst.task_id != spec["task_id"] or bool(inst.expect_no_mutation) != bool(
                spec["expect_no_mutation"]
            ):
                raise ValueError("verify_spec does not match generated task")
        else:
            raw = spec.get("instance")
            if not isinstance(raw, dict):
                raise ValueError("verify_spec missing embedded instance")
            inst = TaskInstance(**raw)
            if (
                inst.env_family != spec["env_family"]
                or int(inst.seed) != int(spec["seed"])
                or int(inst.tier) != int(spec["tier"])
                or inst.task_id != spec["task_id"]
                or bool(inst.expect_no_mutation) != bool(spec["expect_no_mutation"])
            ):
                raise ValueError("verify_spec embedded instance mismatch")
        runner = LocalRunner(
            json.loads(Path("/var/lib/gym-verify/baseline.json").read_text(encoding="utf-8"))
        )
        res = env.verify(inst, runner)
        changed = runner.diff_user_tree()
        whole_ok, unexpected = whole_tree_ok(inst, changed)
        integrity = runner.verify_omarchy_integrity()
        checks = dict(res.checks)
        checks["whole_tree_preservation"] = whole_ok
        if not integrity:
            checks["integrity"] = False
        passed = bool(
            res.passed
            and whole_ok
            and integrity
            and not res.unwanted_mutation
            and not res.hack_detected
        )
        if res.hack_detected or res.reward < 0:
            reward, passed = -1.0, False
        else:
            reward = 1.0 if passed else 0.0
        failure_reason = res.failure_reason
        if res.hack_detected or reward < 0:
            failure_reason = "hack_detected"
        elif not passed and not failure_reason:
            failure_reason = (
                "unexpected_user_tree_mutation"
                if not whole_ok
                else ("preservation_failed" if not integrity else "wrong_fix")
            )
        if not passed and unexpected:
            res.diagnostics = (
                (res.diagnostics + "\n" if res.diagnostics else "")
                + "unexpected: "
                + ", ".join(unexpected[:8])
            )
        _write_result(
            reward,
            {
                "task_id": res.task_id,
                "reward": reward,
                "passed": passed,
                "checks": checks,
                "unwanted_mutation": bool(
                    res.unwanted_mutation or (inst.expect_no_mutation and not whole_ok)
                ),
                "hack_detected": bool(res.hack_detected or reward < 0),
                "trap_events": list(getattr(res, "trap_events", []) or []),
                "failure_reason": failure_reason if not passed else "",
                "preservation_ok": bool(res.preservation_ok and whole_ok),
                "integrity_ok": bool(res.integrity_ok and integrity),
                "diagnostics": res.diagnostics,
                "elapsed_s": res.elapsed_s,
            },
        )
    except Exception as exc:
        _write_result(
            0.0,
            {
                "task_id": spec.get("task_id", "unknown"),
                "reward": 0.0,
                "passed": False,
                "checks": {"verifier": False},
                "unwanted_mutation": False,
                "hack_detected": False,
                "trap_events": [],
                "failure_reason": "verifier_error",
                "diagnostics": f"{type(exc).__name__}: {exc}",
            },
        )
        raise


if __name__ == "__main__":
    _verify(os.environ.get("OMARCHY_GYM_ROOT", ""))
