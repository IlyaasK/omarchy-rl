"""Run from the gym with python3 -B tests/verify_github_prs_wave2c.py."""

import hashlib
import json
import random
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from verify_github_prs import HOST, ROOT, now, remote

from core.firewall import PIN, ContaminationFirewall
from core.registry import discover_envs
from core.sandbox_pool import IMAGE, ContainerSandbox
from envs._sampling import is_healthy
from envs.github_prs._wave2 import SymptomRepair
from envs.github_prs.pr_miner import CATALOG, REVIEWED, validate

PREFIX = "oma-w2cpr-"
TARGETS = {
    "locale_availability_guard": (22030, "1453e720f3c1dd5d162dfa79d15bdc068614be3d"),
    "cpu_allowlist_migration": (23152, "b86ab5402bac1f644c64ee6c7e90f286b5c7da5a"),
}
CONTROLS = dict(starter=0, flawed=0, reference=1, healthy=1, unwanted_edit=0)


def inventory():
    return remote("docker", "ps", "-a", "--filter", "name=^/" + PREFIX, "--format", "{{.Names}}").split()


def audit(envs):
    rows = json.loads(CATALOG.read_text())
    assert len(rows) == len(REVIEWED) == len({row["url"] for row in rows})
    for row in rows:
        validate(row)
    for name, (pr, merge_sha) in TARGETS.items():
        origin = envs[name].origin
        assert origin == ("omacom/omarchy", pr)
        assert envs[name].pinned_source(*origin) == merge_sha
    checks, jobs = [], []
    for env in envs.values():
        for tier in range(1, 5):
            for split, start in (("train", 100000), ("val", 10000)):
                gate = ContaminationFirewall(split)
                for seed in range(start, start + 5):
                    task = env.generate(seed, tier)
                    assert task == env.generate(seed, tier)
                    visible = "\n".join(
                        [task.prompt, task.setup_script, *task.setup_files, *task.setup_files.values()]
                    )
                    assert str(seed) not in visible and "{seed}" not in visible
                    _, world, _, faults, root, register = env.scene(seed, tier)
                    assert task.prompt == env.prompt(world, faults, root, register)
                    assert task.expect_no_mutation == is_healthy(env.env_family, seed, tier)
                    verdict = gate.check_instance(task)
                    assert verdict.passed, (task.task_id, verdict)
                    checks.append(dict(task=task.task_id, split=split, max_jaccard=verdict.max_jaccard))
                healthy = split == "val"
                seed = next(
                    s for s in range(start, start + 100) if is_healthy(env.env_family, s, tier) == healthy
                )
                task = env.generate(seed, tier)
                with patch("envs.github_prs._wave2.is_healthy", return_value=not healthy):
                    opposite = env.generate(seed, tier)
                assert task.expect_no_mutation != opposite.expect_no_mutation
                assert task.prompt == opposite.prompt and task.setup_script == opposite.setup_script
                assert (
                    task.setup_files | task.reference_files == opposite.setup_files | opposite.reference_files
                )
                controls = ("healthy", "unwanted_edit") if healthy else ("starter", "flawed", "reference")
                jobs.extend((env, task, c) for c in controls)
    assert len(checks) == 80 and len(jobs) == 40
    return checks, jobs


def shortcuts(envs):
    """Same features, classifier and seed split as test_shortcuts.py, on Wave 2c only."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_union

    train, held, rates = [], [], {}
    for name, env in envs.items():
        labels = []
        registers = set()
        for i in range(5000):
            seed, tier = 100000 + i, 1 + i % 4
            _, world, _, faults, root, register = env.scene(seed, tier)
            prompt = env.prompt(world, faults, root, register)
            label = is_healthy(name, seed, tier)
            labels.append(label)
            registers.add((register, label))
            (train if i % 5 < 3 else held).append((prompt, label, name))
        assert len(registers) == 6
        rates[name] = sum(labels) / len(labels)
        assert 0.15 <= rates[name] <= 0.25
    features = make_union(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2),
        TfidfVectorizer(analyzer="char", ngram_range=(3, 4), min_df=3),
    )
    x, y, _ = zip(*train)
    texts, truth, names = zip(*held)
    model = LogisticRegression(solver="liblinear", random_state=0).fit(features.fit_transform(x), y)
    scores = model.decision_function(features.transform(texts))
    auc = roc_auc_score(truth, scores)
    by_family = {}
    for name in envs:
        pairs = [(y, s) for y, s, n in zip(truth, scores, names) if n == name]
        by_family[name] = roc_auc_score(*zip(*pairs))
    print("AUC", auc, by_family, flush=True)
    assert all(0.45 <= a <= 0.55 for a in [auc, *by_family.values()])
    return dict(train=len(train), held_out=len(held), healthy_rates=rates, auc=auc, by_family=by_family)


def isolated_faults(env, task, box):
    """After the Tier 4 reference, replace every editable script for each independent fault."""
    key, world, correct, _, root, _ = env.scene(task.seed, task.tier)
    cases = env.cases(world, random.Random(key + "/probes"), task.tier)
    rejected = []
    for fault in env.catalog(world) + env.wrong_fixes(world):
        files = fault.apply(correct)
        box.write_files({f"{root}/{path}": files[path] for path in world["editable"]})
        passed, diagnostics = env.probe(world, root, cases, box)
        assert not passed and json.loads(diagnostics)["failed_cases"], (fault.name, diagnostics)
        rejected.append(fault.name)
    return rejected


def exercise(job):
    env, task, control = job
    box = ContainerSandbox(mode="ssh", host=HOST)
    box.name = PREFIX + uuid.uuid4().hex
    with box:
        config = json.loads(remote("docker", "inspect", "-f", "{{json .HostConfig}}", box.name))
        assert config["NetworkMode"] == "none" and config["AutoRemove"] and config["Runtime"] == "runc"
        assert not config["DeviceRequests"] and not config["Devices"] and config["NanoCpus"] == 10**9
        box.prepare(task.setup_files, task.setup_script)
        rc, _, _ = box.exec(
            'test ! -e /var/lib/gym-verify/setup && '
            "test ! -e /dev/nvidiactl && test ! -e /dev/dri && test ! -e /dev/kfd && test ! -e /dev/nvidia0"
        )
        assert rc == 0
        if control == "unwanted_edit":
            box.write_files(env.cosmetic_edit(task))
        elif control == "flawed":
            box.write_files(task.flawed_controls[0]["files"])
        elif control == "reference":
            box.write_files(task.reference_files)
        assert not box.stop_agent_processes()
        result = env.verify(task, box)
        rejected = isolated_faults(env, task, box) if control == "reference" and task.tier == 4 else []
    expected = CONTROLS[control]
    ok = (
        result.reward == expected
        and result.passed == bool(expected)
        and result.preservation_ok
        and result.integrity_ok
        and result.unwanted_mutation == (control == "unwanted_edit")
        and result.checks["behavior"] == (control not in ("starter", "flawed"))
        and result.diagnostics.startswith('{"failed_cases":')
    )
    if not ok:
        print(control, result, flush=True)
    return dict(
        control=control,
        expected=expected,
        ok=ok,
        container=box.name,
        isolated_rejections=rejected,
        **result.to_dict(),
    )


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    assert IMAGE == "omarchy-sandbox:4.6" and remote("hostname") == HOST
    registry = discover_envs()
    selected = {name: registry[name] for name in TARGETS}
    assert all(isinstance(env, SymptomRepair) for env in selected.values())
    sources = [
        Path(__file__),
        Path(__file__).with_name("verify_github_prs.py"),
        CATALOG,
        *sorted(CATALOG.parent.glob("*.py")),
        ROOT / "envs/_sampling.py",
        ROOT / "envs/_mutators.py",
    ]

    def digests():
        return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}

    report = dict(
        start=now(),
        host=HOST,
        image=IMAGE,
        image_id=remote("docker", "image", "inspect", "-f", "{{.Id}}", IMAGE),
        before=inventory(),
        registry=sorted(registry),
        families=sorted(selected),
        sha256=digests(),
        manifest_sha256=PIN,
        verified_per_container=dict(
            network="none", auto_remove=True, runtime="runc", cpus=1, gpu_devices=0, baseline="root:0700"
        ),
    )
    assert not report["before"], report["before"]
    checks, jobs = audit(selected)
    report.update(firewall=checks, firewall_passed=len(checks), paired_prompts=len(selected) * 4 * 2)
    print("firewall", len(checks), "registry", len(registry), "starting", len(jobs), flush=True)
    try:
        with ThreadPoolExecutor(4) as pool:
            futures = [pool.submit(exercise, job) for job in jobs]
            report["shortcut"] = shortcuts(selected)
            report["results"] = []
            for future in futures:
                report["results"].append(future.result())
                if len(report["results"]) % 10 == 0:
                    print(len(report["results"]), "controls checked", flush=True)
    finally:
        report["remaining"] = inventory()
        print("remaining", report["remaining"], flush=True)
    assert report["sha256"] == digests()
    report["finished"] = now()
    report["passed"] = sum(row["ok"] for row in report["results"])
    Path(__file__).with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["passed"], "/", len(jobs))
    return int(report["passed"] != len(jobs) or bool(report["remaining"]))


if __name__ == "__main__":
    sys.exit(main())
