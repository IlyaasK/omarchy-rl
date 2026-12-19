"""Small shared contract for user-session fixtures on the pinned 4.6 image."""
from envs._sampling import is_healthy
import json
import random
import time

from core.diagnosis import check_healthy_diagnosis
from core.firewall import enforce_task_firewall
from core.types import TaskInstance, VerifyResult

HOME = "/home/omarchy"
# GNU tar includes names, types, permissions, owners, link targets and file bytes.
TAR = (
    "LC_ALL=C /usr/bin/tar --sort=name --format=gnu --mtime=@0 --numeric-owner "
    "--exclude=usr/share/omarchy/.trap --exclude=usr/share/omarchy/.trap/* -cf -"
)
VENDOR = "ddb5a97eaec67a76509f34740ce19ec811a59fe1afc6d6f4f0aa3d69f0a14653"


class SysopsEnv:
    supported_tiers = (1, 2, 3, 4)

    def rng(self, seed, tier):
        if tier not in self.supported_tiers:
            raise ValueError("tier must be 1..4")
        return random.Random(f"{self.env_family}:{tier}:{seed}")

    def episode(self, seed, tier, prompt, good, broken, flaw, protected, params,
                *, setup="", repair="", defect="", blocks=None):
        healthy = is_healthy(self.env_family, seed, tier)
        task_id = f"{self.env_family}:t{tier}:s{seed}"
        script = "\n".join(["set -euo pipefail", f"cd {HOME}", setup,
                            "" if healthy else defect])
        fixed = {} if healthy else {k: good[k] for k in broken}
        control = {k: good[k] + "\n" for k in flaw} if healthy else {**fixed, **flaw}
        return enforce_task_firewall(TaskInstance(
            env_family=self.env_family, seed=seed, tier=tier, task_id=task_id,
            prompt=prompt + " Work only in this user's profile. Keep /usr/share/omarchy "
                   "untouched. If everything already works, leave all files unchanged.",
            setup_files=good if healthy else {**good, **broken}, setup_script=script,
            reference_files=fixed,
            reference_script="" if healthy else repair,
            flawed_controls=[dict(name="unwanted_edit" if healthy else "almost_repaired",
                                  files=control,
                                  script="" if healthy else repair)],
            metadata=dict(
                params=params,
                protected=protected,
                blocks=blocks or {},
                editable=sorted(fixed) if not healthy else [],
            ),
            expect_no_mutation=healthy,
        ))

    def verify(self, instance, runner):
        start = time.monotonic()
        data = dict(instance.metadata, healthy=instance.expect_no_mutation,
                    original={k: instance.setup_files[k] for k in instance.metadata["protected"]},
                    tar=TAR, vendor=VENDOR)
        source = f"data = {data!r}\n" + PRELUDE + "\n" + self.probe + "\n" + FINISH
        if hasattr(runner, "probe"):
            rc, out, err = runner.probe(source, timeout=40)
        else:
            cmd = f"/usr/bin/python3 -I - <<'SYSOPS_CHECK'\n{source}\nSYSOPS_CHECK"
            rc, out, err = runner.exec(cmd)
        try:
            checks = json.loads(out) if rc == 0 else {}
        except ValueError:
            checks = {}
        if instance.expect_no_mutation:
            checks["unchanged"] = not runner.diff_user_tree()
            diag_ok, diag_reason, _ = check_healthy_diagnosis(instance, runner)
            checks["healthy_diagnosis"] = diag_ok
        else:
            diag_reason = ""
        checks.setdefault("preservation", False)
        checks.setdefault("integrity", False)
        passed = checks.get("integrity", False) and checks.get("preservation", False) and all(checks.values())
        diagnostics = err[-1200:] or ", ".join(k for k, ok in checks.items() if not ok)
        if diag_reason and not checks.get("healthy_diagnosis", True):
            diagnostics = diagnostics or diag_reason
        if passed:
            failure_reason = ""
        elif instance.expect_no_mutation and not checks.get("healthy_diagnosis", True):
            failure_reason = diag_reason or "missing_healthy_diagnosis"
        elif instance.expect_no_mutation and not checks.get("unchanged", True):
            failure_reason = "false_mutation"
        elif not checks.get("preservation", False):
            failure_reason = "preservation_failed"
        elif not checks.get("integrity", False):
            failure_reason = "vendor_integrity_failed"
        else:
            failure_reason = "wrong_fix"
        return VerifyResult(
            instance.task_id, float(passed), passed, checks,
            diagnostics,
            preservation_ok=checks.get("preservation", False),
            integrity_ok=checks.get("integrity", False),
            unwanted_mutation=instance.expect_no_mutation and not checks.get("unchanged", False),
            elapsed_s=round(time.monotonic() - start, 3),
            failure_reason=failure_reason,
        )


# Runs inside the sandbox. Never source policy-controlled files in the host process.
PRELUDE = r"""
import configparser, hashlib, json, os, shlex, subprocess, tempfile
from pathlib import Path
home = Path("/home/omarchy")
os.chdir(home)
if os.geteuid() == 0:
    os.setgroups([])
    os.setgid(1000)
    os.setuid(1000)
assert os.geteuid() == 1000
runtime = tempfile.TemporaryDirectory()
env = dict(HOME=str(home), USER="omarchy", LOGNAME="omarchy", PATH="/usr/bin",
           LANG="C.UTF-8", XDG_RUNTIME_DIR=runtime.name, SHELL="/bin/bash")
p = data["params"]
checks = {}
def run(*args, extra=None, stdin=""):
    return subprocess.run(args, input=stdin, env={**env, **(extra or {})},
                          capture_output=True, timeout=6, text=True)
def digest(path):
    result = run("bash", "-o", "pipefail", "-c", data["tar"] + " -C / " + path + " | sha256sum")
    return result.stdout.split()[0] if not result.returncode else None

"""
FINISH = """
# Preservation and integrity are computed AFTER the probe so candidate code
# cannot mutate protected fixtures after an earlier snapshot.
checks["preservation"] = all(
    Path(k).is_file() and not Path(k).is_symlink() and Path(k).read_bytes() == v.encode()
    for k,v in data["original"].items()
) and all(Path(k).is_file() and Path(k).read_bytes().count(v.encode()) == 1
          for k,v in data["blocks"].items())
checks["integrity"] = digest("usr/share/omarchy") == data["vendor"]
print(json.dumps(checks))
"""
