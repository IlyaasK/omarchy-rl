"""Small executable regressions. Only inputs cross the sandbox boundary."""

from envs._sampling import _draw, is_healthy, opaque_tag
import json
import random
import shlex
from functools import lru_cache

from core.diagnosis import check_healthy_diagnosis
from core.firewall import ContaminationFirewall, infer_split
from core.types import TaskInstance, VerifyResult
from .pr_miner import CATALOG, validate


@lru_cache
def source(repo, pr):
    (row,) = [r for r in json.loads(CATALOG.read_text()) if (r["repo"], r["pr"]) == (repo, pr)]
    validate(row)
    return row["merge_sha"]


class Repair:
    supported_tiers = (1, 2, 3, 4)

    target = "helper.py"
    companions = ()

    def fixture(self, key, tier):
        spec, correct, errors = self.program(key, tier)
        broken, partial = random.Random(key).sample(errors, 2)
        footer = "\nimport json, sys\njson.dump([run(item) for item in json.load(sys.stdin)], sys.stdout)\n"
        spec += (
            " Read a JSON array from stdin and write one JSON array of results in order. "
            "Try python3 -IB helper.py < sample.json in its directory."
        )
        sample = json.dumps([a for a, _ in self.cases(key + "/sample", tier)], indent=2)
        return spec, correct + footer, broken + footer, partial + footer, {"sample.json": sample}

    def case_key(self, seed, tier):
        return f"{self.env_family}:t{tier}:s{seed}"

    def generate(self, seed, tier=1):
        if tier not in self.supported_tiers:
            raise ValueError("unsupported tier")
        key = f"{self.env_family}:t{tier}:s{seed}"
        root = f"/home/omarchy/{self.env_family}-{opaque_tag(self.env_family, seed, tier)}"
        path = root + "/" + self.target
        spec, correct, broken, partial, fixtures = self.fixture(self.case_key(seed, tier), tier)
        healthy = is_healthy(self.env_family, seed, tier)
        split = infer_split(seed)
        task = TaskInstance(
            self.env_family,
            seed,
            tier,
            key,
            f"Check {path} in this local Omarchy integration. {spec} "
            f"Only edit {self.target} if needed. If already correct, leave everything untouched.",
            setup_files={
                path: correct if healthy else broken,
                **{root + "/" + k: v for k, v in fixtures.items()},
            },
            reference_files={} if healthy else {path: correct},
            flawed_controls=[dict(name="partial", files={path: partial}, script="")],
            metadata=dict(root=root, split=split, merge_sha=source(*self.origin)),
            expect_no_mutation=healthy,
        )
        if self.companions:
            task.metadata["related_merges"] = [source(*pr) for pr in self.companions]
        report = ContaminationFirewall(split).check_instance(task)
        # The core scan CLI deliberately generates out-of-namespace negative
        # controls and reports their rejection itself. Never admit them to a split.
        if report.reasons == ("seed_namespace",):
            task.metadata["split"] = "invalid"
        elif not report.passed:
            raise ValueError((key, report.reasons))
        else:
            object.__setattr__(task, "_firewall_checked", split)
        return task

    def verify(self, instance, runner):
        root = instance.metadata["root"]
        path = root + "/" + self.target
        # Probes may run candidate code; preservation is computed afterwards.
        behavior = self.probe(instance, runner)
        changed = set(runner.diff_user_tree())
        preserved = not (changed - {root, path})
        unchanged = not changed
        integrity = runner.verify_omarchy_integrity()
        unwanted = instance.expect_no_mutation and not unchanged
        checks = dict(behavior=behavior, preservation=preserved, integrity=integrity, restraint=not unwanted)
        if instance.expect_no_mutation:
            diag_ok, diag_reason, _ = check_healthy_diagnosis(instance, runner)
            checks["healthy_diagnosis"] = diag_ok
        else:
            diag_reason = ""
        ok = all(checks.values())
        if ok:
            failure_reason = ""
        elif instance.expect_no_mutation and not checks.get("healthy_diagnosis", True):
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
            diagnostics=diag_reason,
            preservation_ok=preserved,
            integrity_ok=integrity,
            unwanted_mutation=unwanted,
            failure_reason=failure_reason,
        )

    def probe(self, instance, runner):
        root = instance.metadata["root"]
        cases = list(self.cases(self.case_key(instance.seed, instance.tier) + "/probes", instance.tier))
        inputs, expected = zip(*cases)
        command = f"cd {root} && test -f helper.py && test ! -L helper.py && /usr/bin/python3 -IB helper.py"
        rc, output, _ = runner.exec(command + " <<< " + shlex.quote(json.dumps(inputs)))
        try:
            behavior = rc == 0 and json.dumps(json.loads(output), sort_keys=True) == json.dumps(
                expected, sort_keys=True
            )
        except (ValueError, RecursionError):
            behavior = False
        return behavior


class KeyedRepair(Repair):
    def case_key(self, seed, tier):
        return (
            _draw(self.env_family, seed, tier, b"pr-scenarios")
            .hex()
            .translate(str.maketrans("0123456789", "ghijklmnop"))
        )
