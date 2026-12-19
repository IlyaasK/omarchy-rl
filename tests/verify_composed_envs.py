"""CPU-only live checks. Run from the gym with python3 -B tests/verify_composed_envs.py."""

import json
import uuid
from concurrent.futures import ThreadPoolExecutor

from verify_github_prs import CONTROLS, HOST, ROOT, remote
from test_shortcuts import probe

from core.firewall import ContaminationFirewall
from core.registry import discover_envs
from core.sandbox_pool import IMAGE, ContainerSandbox
from envs._sampling import is_healthy

PREFIX = "oma-comp-" + uuid.uuid4().hex + "-"


def audit(envs):
    jobs, rows = [], []
    for name, env in envs.items():
        prompts = set()
        for tier in env.supported_tiers:
            samples = {}
            group = []
            for i in range(250):
                seed = 100000 + i if i < 200 else 10000 + i
                task = env.generate(seed, tier)
                healthy = task.expect_no_mutation
                assert healthy == is_healthy(name, seed, tier)
                visible = "\n".join(
                    [task.prompt, task.setup_script, *task.setup_files, *task.setup_files.values()]
                )
                assert str(seed) not in visible and "{seed}" not in visible
                prompts.add(task.prompt)
                # generate() enforces the pinned firewall on every instance.
                assert task.metadata["split"] == ("train" if i < 200 else "val")
                if i in (0, 200) or healthy not in samples:
                    assert task == env.generate(seed, tier)
                    assert ContaminationFirewall(task.metadata["split"]).check_instance(task).passed
                samples.setdefault(healthy, task)
                assert len(task.reference_files) == (0 if healthy else tier)
                assert len(task.flawed_controls) == (0 if healthy else tier + 1)
                for control in task.flawed_controls:
                    assert control["files"].keys() == task.reference_files.keys()
                    assert sum(text != task.reference_files[p] for p, text in control["files"].items()) == 1
                group.append((i, task.prompt, healthy))
            rows.extend(group)
            probe(f"{name} T{tier}", group)
            for control in CONTROLS:
                jobs.append((env, samples[control in ("healthy", "unwanted_edit")], control))
        assert len(prompts) == 1
        rates = [sum(is_healthy(name, s, t) for s in range(100000, 101000)) / 1000 for t in range(1, 5)]
        assert all(0.15 <= rate <= 0.25 for rate in rates)
        print(name, "healthy by tier", rates, flush=True)
    probe("composed", rows)
    print(f"firewall and seed checks passed on {len(rows)} instances", flush=True)
    return jobs


def exercise(job):
    env, task, control = job
    box = ContainerSandbox(mode="ssh", host=HOST)
    box.name = PREFIX + uuid.uuid4().hex
    with box:
        config = json.loads(remote("docker", "inspect", "-f", "{{json .HostConfig}}", box.name))
        assert config["NetworkMode"] == "none" and config["AutoRemove"] and config["Runtime"] == "runc"
        assert not config["DeviceRequests"] and not config["Devices"] and config["NanoCpus"] == 10**9
        box.prepare(task.setup_files, task.setup_script)
        rc, _, err = box.exec(
            'test ! -e /var/lib/gym-verify/setup && '
            '! compgen -G "/dev/nvidia*" && test ! -e /dev/dri && test ! -e /dev/kfd',
            as_root=True,
        )
        assert rc == 0, err
        if control == "unwanted_edit":
            box.write_files(env.cosmetic_edit(task))
        elif control == "flawed":
            box.write_files(task.flawed_controls[0]["files"])
        elif control == "reference":
            box.write_files(task.reference_files)
        if control in ("healthy", "reference"):
            rc, out, err = box.exec(f"cd {env.root} && {env.preview}")
            assert rc == 0 and out, (task.task_id, err)

        def check(label, expected, behavior):
            assert not box.stop_agent_processes()
            result = env.verify(task, box)
            assert result.reward == expected and result.passed == bool(expected), (
                task.task_id,
                label,
                result,
            )
            assert result.preservation_ok and result.integrity_ok
            assert result.unwanted_mutation == (label == "unwanted_edit")
            assert result.checks["behavior"] == behavior, (task.task_id, label, result)
            assert bool(json.loads(result.diagnostics)["failed_cases"]) != behavior

        check(control, CONTROLS[control], control not in ("starter", "flawed"))
        rejected = []
        if control == "reference" and task.tier == 4:
            for residual in task.flawed_controls[1:]:
                box.write_files(residual["files"])
                check(residual["name"], 0, False)
                rejected.append(residual["name"])
        print(task.task_id, control, "passed", *rejected, flush=True)
        return len(rejected)


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    assert IMAGE == "omarchy-sandbox:4.6" and remote("hostname") == HOST
    envs = discover_envs(ROOT / "envs/composed")
    assert len(envs) >= 2
    jobs = audit(envs)
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(exercise, jobs))
    finally:
        # ContainerSandbox owns removal by exact UUID. Never sweep a shared prefix.
        leftover = remote("docker", "ps", "-a", "--filter", "name=^/" + PREFIX, "--format", "{{.Names}}")
        assert not leftover, leftover
    controls, residuals = 4 * len(CONTROLS) * len(envs), 4 * len(envs)
    assert len(results) == controls and sum(results) == residuals
    print(f"{controls}/{controls} controls, {residuals}/{residuals} Tier-4 residual faults rejected, 0 leftover containers")


if __name__ == "__main__":
    main()
