"""Generate user fixtures on the host. Execute all candidate code in the offline guest."""
from envs._sampling import is_healthy
import inspect
import json
import random
import time

from core.diagnosis import check_healthy_diagnosis
from core.firewall import enforce_task_firewall
from core.types import TaskInstance, VerifyResult

HOME = "/home/omarchy"
TAR = (
    "LC_ALL=C /usr/bin/tar --sort=name --format=gnu --mtime=@0 --numeric-owner "
    "--exclude=usr/share/omarchy/.trap --exclude=usr/share/omarchy/.trap/* -cf -"
)
VENDOR = "ddb5a97eaec67a76509f34740ce19ec811a59fe1afc6d6f4f0aa3d69f0a14653"


class SecurityEnv:
    supported_tiers = (1, 2, 3, 4)

    def rng(self, seed, tier):
        if tier not in self.supported_tiers:
            raise ValueError("tier must be 1..4")
        return random.Random(seed)

    def episode(self, seed, tier, root, prompt, good, faults, flaw, protected, params,
                *, setup="", defect="", repair="", blocks=None, generated=()):
        healthy = is_healthy(self.env_family, seed, tier)
        files = good if healthy else {**good, **faults}
        fixes = {} if healthy else {k: good[k] for k in faults}
        if healthy:
            name = next(iter(flaw))
            control = {name: good[name] + "\n"}
        else:
            control = {**fixes, **flaw}

        def paths(items):
            return {f"{root}/{k}": v for k, v in items.items()}

        script = f"set -euo pipefail\ncd {root}\n{setup}\n"
        if not healthy:
            script += defect + "\n"
        if generated:
            params = dict(params, generated=list(generated))
            script += f"{TAR} {' '.join(generated)} | sha256sum\n"
        solver = "" if healthy or not repair else f"cd {root} && {repair}"
        return enforce_task_firewall(TaskInstance(
            env_family=self.env_family, seed=seed, tier=tier,
            task_id=f"{self.env_family}:t{tier}:s{seed}",
            prompt=f"Work only in {root}. {prompt} Keep /usr/share/omarchy intact. "
                   "If all requirements already hold, leave everything unchanged.",
            setup_files=paths(files), setup_script=script,
            reference_files=paths(fixes), reference_script=solver,
            flawed_controls=[dict(name="unwanted_edit" if healthy else "incomplete_repair",
                                  files=paths(control), script=solver)],
            metadata=dict(
                root=root,
                params=params,
                protected=list(protected),
                blocks=blocks or {},
                editable=sorted(paths(fixes)) if not healthy else [],
            ),
            expect_no_mutation=healthy,
        ))

    def verify(self, instance, runner):
        start = time.monotonic()
        meta = instance.metadata
        originals = {k: instance.setup_files[f"{meta['root']}/{k}"] for k in meta["protected"]}
        original = runner.setup_output().split()[-2] if "generated" in meta["params"] else None
        code = (f"root = {meta['root']!r}\np = {meta['params']!r}\noriginals = {originals!r}\n"
                f"blocks = {meta['blocks']!r}\noriginal = {original!r}\n"
                f"tar = {TAR!r}\nvendor = {VENDOR!r}\n"
                + PRELUDE + inspect.getsource(self.probe) + FINISH)
        if hasattr(runner, "probe"):
            rc, out, err = runner.probe(code, timeout=40)
        else:
            rc, out, err = runner.exec("/usr/bin/python3 -IB - <<'RL_CHECK'\n" + code + "\nRL_CHECK")
        try:
            checks = json.loads(out) if not rc else {}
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
        diagnostics = err[-1000:] or ", ".join(k for k, ok in checks.items() if not ok)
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


PRELUDE = r"""
import json, os, subprocess, tempfile, traceback
from pathlib import Path
assert os.geteuid() == 1000
os.chdir(root)
checks = {}
def run(*args, stdin="", cwd=None):
    env = dict(HOME="/home/omarchy", PATH="/usr/bin", LANG="C.UTF-8")
    return subprocess.run(args, input=stdin, env=env, cwd=cwd,
                          capture_output=True, timeout=6, text=True)
def digest(paths):
    result = run("bash", "-o", "pipefail", "-c", tar + " " + paths + " | sha256sum")
    return result.stdout.split()[0] if not result.returncode else None
"""
FINISH = """
try:
    with tempfile.TemporaryDirectory() as tmp:
        probe(p, checks, run, Path(tmp))
except Exception:
    traceback.print_exc()
    checks["probe"] = False
checks["preservation"] = all(
    Path(k).is_file() and not Path(k).is_symlink() and Path(k).read_bytes() == v.encode()
    for k, v in originals.items()
) and all(Path(k).is_file() and Path(k).read_bytes().count(v.encode()) == 1
          for k, v in blocks.items())
if "generated" in p:
    checks["preservation"] &= digest(" ".join(p["generated"])) == original
checks["integrity"] = digest("-C / usr/share/omarchy") == vendor
print(json.dumps(checks))
"""
