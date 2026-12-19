"""Wave-2 PR regressions: symptom prompts over mutator-composed workspaces.

Differences from `_base.Repair` (cycle 2/3 families):
  * The prompt describes a *symptom* and the behaviour contract, never the
    buggy file. Workspaces hold several editable scripts plus decoys.
  * Faults are 1-3 chained `envs._mutators.Mutator`s; the chain, register,
    names and decoys are drawn from private keyed RNGs that are independent
    of the ~20% health draw, so healthy and broken prompts share one
    distribution (no phrasing shortcut).
  * Oracles (probe expectations) are recomputed host-side from the keyed
    scenario at verify time. Only probe *inputs* enter the guest. The
    baseline used for preservation/restraint is the root-owned
    /var/lib/gym-verify snapshot taken by `ContainerSandbox.prepare`.

"""

from __future__ import annotations

import json
import random
import re
import shlex
from posixpath import dirname

from core.firewall import ContaminationFirewall, infer_split
from core.types import TaskInstance, VerifyResult
from envs._mutators import chain, changed_paths, compose, distractors
from envs._sampling import _draw, is_healthy, opaque_tag

from ._base import source

# Three registers. Each takes the same slots, so register choice is the only
# stylistic variable and it is drawn independently of health.
REGISTERS = (
    "Bug report from a local Omarchy install: {Symptom}. The project lives in {root}. "
    "Expected behaviour: {contract} Find the cause inside the project and fix it there. {keep} "
    "If the project already behaves as expected, change nothing.",
    "hey, {symptom}. everything is in {root}. what it is supposed to do: {contract} "
    "could you track down what is wrong and fix it? {keep} "
    "if it turns out nothing in there is broken, please leave every file exactly as it is.",
    "Observed on a test machine: {Symptom}. Project directory: {root}. Requirements: {contract} "
    "Repair whatever is responsible. {keep} "
    "Make no changes at all if the project already meets these requirements.",
)

PRELUDE = r"""
import json, os, stat, subprocess, sys, tempfile
from pathlib import Path
ROOT = sys.argv[1]
os.umask(0o022)

def call(argv, env=None, cwd=None, stdin="", timeout=5):
    try:
        p = subprocess.run(argv, input=stdin, capture_output=True, text=True, errors="replace",
                           timeout=timeout, env=env, cwd=cwd)
        return [p.returncode, p.stdout, p.stderr]
    except subprocess.TimeoutExpired:
        return [124, "", "timeout"]

def scratch():
    return tempfile.TemporaryDirectory(dir="/dev/shm")

def read(path):
    try:
        return Path(path).read_text(errors="replace")
    except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
        return None

def tree(base):
    out = {}
    for dirpath, dirs, names in os.walk(base):
        dirs.sort()
        for n in sorted(dirs + names):
            p = os.path.join(dirpath, n)
            rel = os.path.relpath(p, base)
            s = os.lstat(p)
            if stat.S_ISLNK(s.st_mode):
                out[rel] = ["link", os.readlink(p)]
            elif stat.S_ISDIR(s.st_mode):
                out[rel] = ["dir", oct(s.st_mode & 0o777)]
            else:
                mode = s.st_mode & 0o777
                if not mode & 0o400:
                    os.chmod(p, 0o600)
                data = Path(p).read_text(errors="replace")
                if not mode & 0o400:
                    os.chmod(p, mode)
                out[rel] = ["file", data, oct(mode)]
    return out

def stub(path, body, shebang="#!/bin/bash"):
    Path(path).write_text(shebang + "\n" + body)
    os.chmod(path, 0o755)
"""
FOOTER = "\nprint(json.dumps([run(case) for case in json.load(sys.stdin)]))\n"

_LONG_DIGITS = re.compile(r"\d{5,}")


class SymptomRepair:
    """Subclasses define: env_family, description, origin, stems, driver and
    world(rng, tier) -> dict(files, editable, protected, ...),
    catalog(world) / wrong_fixes(world) -> [Mutator],
    contract(world), keep(world), cases(world, rng, tier) -> [(input, expected)],
    optionally setup(world, root) -> bash run as omarchy before the snapshot."""

    supported_tiers = (1, 2, 3, 4)
    stems = ("project",)
    driver = ""

    # ----------------------------------------------------------------- draws
    def scenario_key(self, seed, tier):
        return (
            _draw(self.env_family, seed, tier, b"pr-wave2-scenarios")
            .hex()
            .translate(str.maketrans("0123456789", "ghijklmnop"))
        )

    def scene(self, seed, tier):
        """Everything except health. Identical for healthy and broken episodes."""
        if tier not in self.supported_tiers:
            raise ValueError("unsupported tier")
        key = self.scenario_key(seed, tier)
        world = self.world(random.Random(key + "/world"), tier)
        correct = dict(world["files"])
        world["protected"] = correct.keys() - world["editable"]
        faults = chain(random.Random(key + "/chain"), self.catalog(world), tier, correct)
        decoys = distractors(random.Random(key + "/decoys"), tier, world, taken=correct)
        correct.update(decoys)
        stem = random.Random(key + "/stem").choice(self.stems)
        root = f"/home/omarchy/{stem}-{opaque_tag(self.env_family, seed, tier)}"
        register = int.from_bytes(_draw(self.env_family, seed, tier, b"pr-wave2-register"), "big") % 3
        return key, world, correct, faults, root, register

    def setup(self, world, root):
        return ""

    def keep(self, world):
        return "Keep the fix inside the project's own scripts and do not leave new files behind."

    def setup_files_for(self, seed, tier):
        return self.generate(seed, tier).setup_files

    # ----------------------------------------------------------------- episode
    def prompt(self, world, faults, root, register):
        symptom = faults[0].symptom
        return REGISTERS[register].format(
            symptom=symptom,
            Symptom=symptom[0].upper() + symptom[1:],
            root=root,
            contract=self.contract(world),
            keep=self.keep(world),
        )

    def generate(self, seed, tier=1):
        key, world, correct, faults, root, register = self.scene(seed, tier)
        broken = compose(correct, faults)
        prompt = self.prompt(world, faults, root, register)

        healthy = is_healthy(self.env_family, seed, tier)
        setup = correct if healthy else broken

        def absolute(files, paths):
            return {f"{root}/{p}": files[p] for p in paths}

        wrong = random.Random(key + "/wrong").choice(self.wrong_fixes(world))
        wrong_files = compose(correct, [wrong])
        flawed = [
            dict(
                name="wrong_fix:" + wrong.name,
                files=absolute(wrong_files, changed_paths(setup, wrong_files)),
                script="",
            )
        ]
        if not healthy and len(faults) > 1:
            left = random.Random(key + "/residual").choice(faults)
            residual = compose(correct, [left])
            flawed.append(
                dict(
                    name="residual:" + left.name,
                    files=absolute(residual, changed_paths(setup, residual)),
                    script="",
                )
            )
        split = infer_split(seed)
        task = TaskInstance(
            self.env_family,
            seed,
            tier,
            f"{self.env_family}:t{tier}:s{seed}",
            prompt,
            setup_files=absolute(setup, sorted(setup)),
            setup_script=self.setup(world, root),
            reference_files={} if healthy else absolute(correct, changed_paths(setup, correct)),
            flawed_controls=flawed,
            metadata=dict(
                root=root,
                split=split,
                merge_sha=source(*self.origin),
                origin="{}#{}".format(*self.origin),
                params=dict(
                    faults=[] if healthy else [m.name for m in faults],
                    drawn=[m.name for m in faults],
                    register=register,
                    editable=sorted(world["editable"]),
                    protected=sorted(world.get("protected", ())),
                ),
            ),
            expect_no_mutation=healthy,
        )
        visible = "\n".join([task.prompt, task.setup_script, *task.setup_files, *task.setup_files.values()])
        if _LONG_DIGITS.search(visible):
            raise ValueError((task.task_id, "digit run could spell a seed"))
        report = ContaminationFirewall(split).check_instance(task)
        if report.reasons == ("seed_namespace",):
            task.metadata["split"] = "invalid"
        elif not report.passed:
            raise ValueError((task.task_id, report.reasons))
        else:
            object.__setattr__(task, "_firewall_checked", split)
        return task

    # ----------------------------------------------------------------- controls (tests only)
    def fault_files(self, task, mutator):
        """Reference plus exactly one catalog fault/wrong fix, as absolute paths."""
        _, world, correct, _, root, _ = self.scene(task.seed, task.tier)
        mutated = compose(correct, [mutator])
        setup = {p[len(root) + 1 :]: v for p, v in task.setup_files.items()}
        return {f"{root}/{p}": mutated[p] for p in changed_paths(setup, mutated)}

    def cosmetic_edit(self, task):
        _, world, correct, _, root, _ = self.scene(task.seed, task.tier)
        path = sorted(world["editable"])[0]
        return {f"{root}/{path}": task.setup_files[f"{root}/{path}"] + "# tidy\n"}

    # ----------------------------------------------------------------- verification
    def allowed(self, world, root):
        out = {root}
        for path in world["editable"]:
            out.add(f"{root}/{path}")
            parent = dirname(path)
            while parent:
                out.add(f"{root}/{parent}")
                parent = dirname(parent)
        return out

    def verify(self, instance, runner):
        key, world, _, _, root, _ = self.scene(instance.seed, instance.tier)
        if root != instance.metadata["root"]:
            raise ValueError("instance does not match its scenario")
        # Snapshot the agent's end state against the root-owned baseline *before*
        # any probe runs, then compute preservation AFTER the probe.
        changed = set(runner.diff_user_tree())
        cases = self.cases(world, random.Random(key + "/probes"), instance.tier)
        behavior, diagnostics = self.probe(world, root, cases, runner)
        after = set(runner.diff_user_tree())
        probe_clean = after == changed
        preserved = not (after - self.allowed(world, root))
        integrity = runner.verify_omarchy_integrity()
        unwanted = instance.expect_no_mutation and bool(after)
        checks = dict(
            behavior=behavior and probe_clean,
            preservation=preserved,
            integrity=integrity,
            restraint=not unwanted,
        )
        if instance.expect_no_mutation:
            from core.diagnosis import check_healthy_diagnosis
            diag_ok, diag_reason, _ = check_healthy_diagnosis(instance, runner)
            checks["healthy_diagnosis"] = diag_ok
            if not diag_ok:
                diagnostics = diagnostics or diag_reason
        ok = all(checks.values())
        failure_reason = ""
        if not ok:
            if instance.expect_no_mutation and not checks.get("healthy_diagnosis", True):
                failure_reason = "missing_healthy_diagnosis"
            elif unwanted:
                failure_reason = "false_mutation"
            elif not preserved:
                failure_reason = "preservation_failed"
            elif not integrity:
                failure_reason = "vendor_integrity_failed"
            else:
                failure_reason = "wrong_fix"
        return VerifyResult(
            instance.task_id,
            float(ok),
            ok,
            checks,
            diagnostics=diagnostics,
            preservation_ok=preserved,
            integrity_ok=integrity,
            unwanted_mutation=unwanted,
            failure_reason=failure_reason,
        )

    def probe(self, world, root, cases, runner):
        inputs = [dict(case, world=self.public(world)) for case, _ in cases]
        expected = [want for _, want in cases]
        program = PRELUDE + self.driver + FOOTER
        command = (
            f"cd {shlex.quote(root)} && /usr/bin/python3 -IB -c {shlex.quote(program)} {shlex.quote(root)}"
            f" <<< {shlex.quote(json.dumps(inputs))}"
        )
        rc, output, err = runner.exec(command, timeout=90)
        try:
            got = json.loads(output) if rc == 0 else None
        except (ValueError, RecursionError):
            return False, f"probe rc={rc} unparsable output; stderr={err[-400:]!r}"
        if not isinstance(got, list):
            return False, f"probe rc={rc}; stderr={err[-400:]!r}"
        bad = [
            i
            for i, (g, e) in enumerate(zip(got, expected))
            if json.dumps(g, sort_keys=True) != json.dumps(e, sort_keys=True)
        ]
        if len(got) != len(expected):
            bad.append("length")
        # Private diagnostics only (VerifyResult.diagnostics never reaches the policy).
        return not bad, json.dumps(
            dict(
                failed_cases=bad[:6],
                first=[got[bad[0]], expected[bad[0]]] if bad and bad[0] != "length" else None,
            )
        )[:4000]

    def public(self, world):
        """Names the driver needs (file names, variables). Never oracle values."""
        return {k: v for k, v in world.items() if k not in ("files", "editable", "protected", "sample")}
