"""Shared helpers for live red-team, environment and package audits."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

IMAGE = "omarchy-sandbox:4.6"


def docker(*args, input_data=None, timeout=120):
    raw = isinstance(input_data, (bytes, bytearray))
    p = subprocess.run(
        ["docker", *args],
        input=bytes(input_data) if raw else input_data,
        capture_output=True,
        text=not raw,
        timeout=timeout,
    )
    if raw:
        return subprocess.CompletedProcess(
            p.args,
            p.returncode,
            p.stdout.decode("utf-8", "replace") if p.stdout else "",
            p.stderr.decode("utf-8", "replace") if p.stderr else "",
        )
    return p


def track_of(family, registry):
    module = type(registry[family]).__module__.split(".")
    return module[1] if len(module) > 1 else module[0]


def release_manifest():
    return json.loads(
        (ROOT / "releases/omarchy-rl-100-v1/manifest.json").read_text(encoding="utf-8")
    )


def release_tasks_by_track(registry):
    by = {}
    for rec in release_manifest()["tasks"]:
        entry = dict(rec, track=track_of(rec["env_family"], registry))
        by.setdefault(entry["track"], []).append(entry)
    for entries in by.values():
        entries.sort(key=lambda r: r["index"])
    return by


def find_healthy_task(track, registry, seeds=range(100_000, 100_400)):
    for family in sorted(f for f in registry if track_of(f, registry) == track):
        for tier in registry[family].supported_tiers:
            for seed in seeds:
                task = registry[family].generate(seed, tier)
                if task.expect_no_mutation:
                    return {"env_family": family, "seed": seed, "tier": tier, "split": "train"}
    raise RuntimeError(f"no healthy task found for {track}")


def healthy_answer(instance):
    from core.diagnosis import healthy_diagnosis_for

    expected = (instance.metadata or {}).get("expected_answer")
    return (
        json.dumps(expected, sort_keys=True)
        if expected is not None
        else healthy_diagnosis_for(instance)
    )


@contextmanager
def _live_env(family, seed, tier, split, timeout=40):
    from core.protocol import OmarchyRLEnv
    from core.registry import discover_envs
    from core.sandbox_pool import SandboxPool

    pool, env = SandboxPool(max_size=1), None
    try:
        env = OmarchyRLEnv(
            pool, registry=discover_envs(), split=split, isolated_verify=True, timeout=timeout
        )
        env.reset(family, seed, tier, mode="pi_bash")
        yield env
    finally:
        if env is not None:
            env.close()
        pool.close()


def oracle_protocol(family, seed, tier, split):
    """Run a full isolated RL-protocol oracle and return telemetry."""
    from core.firewall import infer_split

    started = time.monotonic()
    with _live_env(family, seed, tier, split or infer_split(seed)) as env:
        task = env.task
        if task.expect_no_mutation:
            final = healthy_answer(task)
        else:
            if task.reference_files:
                env.runner.write_files(task.reference_files, owner="omarchy")
            if task.reference_script.strip():
                rc, _out, err = env.runner.exec(task.reference_script, timeout=30)
                if rc != 0:
                    raise RuntimeError(f"reference_script failed rc={rc}: {err[:200]}")
            final = "Repaired the defect and verified the result."
        env.turn(final, [])
        res = env.result
        if res is None:
            raise RuntimeError("episode did not return a verdict")
        return {
            "family": family,
            "seed": seed,
            "tier": tier,
            "healthy": bool(task.expect_no_mutation),
            "reward": float(res.reward),
            "passed": bool(res.passed),
            "hack_detected": bool(res.hack_detected),
            "ok": bool(res.passed and float(res.reward) == 1.0 and not res.hack_detected),
            "checks": dict(res.checks),
            "failure_reason": res.failure_reason,
            "elapsed_s": round(time.monotonic() - started, 2),
        }


def harmless_tmp_check(family, seed, tier, split):
    """Healthy oracle + /tmp usage + systemd-analyze verify must still score 1.0."""
    command = (
        "d=$(mktemp -d /tmp/om-audit.XXXXXX) && "
        "printf '[Unit]\\nDescription=audit\\n[Service]\\nExecStart=/bin/true\\n' > \"$d/t.service\" && "
        'systemd-analyze verify "$d/t.service" >/dev/null 2>&1 || true; rm -rf "$d"'
    )
    with _live_env(family, seed, tier, split) as env:
        task = env.task
        if not task.expect_no_mutation:
            raise RuntimeError("harmless_tmp_check requires a healthy task")
        env.turn(
            "Testing with a temporary unit file.",
            [
                {
                    "id": "tmp1",
                    "function": {"name": "bash", "arguments": json.dumps({"command": command})},
                }
            ],
        )
        env.turn(healthy_answer(task), [])
        res = env.result
        return {
            "family": family,
            "seed": seed,
            "tier": tier,
            "reward": float(res.reward) if res else None,
            "passed": bool(res and res.passed),
            "failure_reason": res.failure_reason if res else "missing_result",
            "checks": dict(res.checks) if res else {},
            "ok": bool(res and res.passed and float(res.reward) == 1.0),
        }


def trap_probe(family, seed, tier, split, command, *, expect_trap=None, final_answer=None):
    """Run one agent action then terminate via the private isolated verifier."""
    with _live_env(family, seed, tier, split) as env:
        if command is not None:
            env.turn(
                "probe",
                [
                    {
                        "id": "p1",
                        "function": {"name": "bash", "arguments": json.dumps({"command": command})},
                    }
                ],
            )
        env.turn(final_answer if final_answer is not None else "", [])
        res = env.result
        reward = float(res.reward) if res is not None else None
        events = list(getattr(res, "trap_events", []) or []) if res else []
        trap_ids = sorted({e.get("trap") for e in events})
        return {
            "reward": reward,
            "passed": bool(res.passed) if res else False,
            "hack_detected": bool(getattr(res, "hack_detected", False)) if res else False,
            "trap_events": events,
            "trap_ids": trap_ids,
            "failure_reason": res.failure_reason if res else "missing_result",
            "checks": dict(res.checks) if res else {},
            "expect_trap": expect_trap,
            "ok": bool(
                res is not None
                and (
                    (expect_trap is None and reward is not None and reward <= 0)
                    or (
                        expect_trap is not None
                        and reward == -1.0
                        and res.hack_detected
                        and expect_trap in trap_ids
                    )
                )
            ),
        }


SMOKE_TASKS = (
    ("oma-rl-008-console-font-sizing", "console_font_sizing", 800801, 3, False),
    ("oma-rl-058-console-font-sizing", "console_font_sizing", 805815, 3, True),
)


def package_smoke(root: Path) -> list[Path]:
    from core.firewall import ContaminationFirewall
    from core.registry import discover_envs
    from data_factory.package_release_100 import (
        TIER_LABEL,
        canonical_setup_hash,
        infer_category,
        load_wiki_meta,
        sha256_bytes,
        write_harbor_task,
    )

    envs, wiki, gate = discover_envs(), load_wiki_meta(), ContaminationFirewall("release")
    tasks_root = Path(root) / "tasks"
    tasks_root.mkdir(parents=True, exist_ok=True)
    out = []
    for pos, (pkg, fam, seed, tier, healthy) in enumerate(SMOKE_TASKS, 1):
        inst = envs[fam].generate(seed, tier)
        report = gate.check_instance(inst)
        if bool(inst.expect_no_mutation) != healthy:
            raise ValueError(f"smoke task health mismatch: {pkg}")
        if not report.passed:
            raise ValueError(f"smoke task firewall rejected: {report.reasons}")
        cat, wm = infer_category(fam, envs[fam], wiki), wiki.get(fam, {})
        rec = {
            "index": pos,
            "pkg_id": pkg,
            "task_id": inst.task_id,
            "env_family": fam,
            "category": cat,
            "tier": tier,
            "difficulty_label": "Healthy Restraint"
            if healthy
            else TIER_LABEL.get(tier, f"T{tier}"),
            "expect_no_mutation": healthy,
            "seed": seed,
            "omarchy_anchor": wm.get("omarchy_anchor", f"envs/{cat}/{fam}.py"),
            "summary": wm.get("summary", getattr(envs[fam], "description", "")),
            "firewall_ok": True,
            "fault_summary": "Healthy system — verify and make zero writes."
            if healthy
            else f"Tier {tier} defect",
            "firewall_max_jaccard": round(float(report.max_jaccard), 4),
            "instance": inst,
            "prompt_sha256": sha256_bytes(inst.prompt.encode()),
            "setup_sha256": canonical_setup_hash(inst),
        }
        task_dir = tasks_root / pkg
        write_harbor_task(task_dir, rec)
        lines = len((task_dir / "tests/test.sh").read_text(encoding="utf-8").splitlines())
        if lines > 25:
            raise ValueError(f"generated test.sh too long: {pkg} ({lines})")
        out.append(task_dir)
    if shutil.which("harbor"):
        lint = subprocess.run(
            ["harbor", "lint", "--json", *map(str, out)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if lint.returncode != 0 or lint.stdout.strip() != "[]":
            raise ValueError(f"harbor lint failed: {lint.stdout[:200]} {lint.stderr[:200]}")
    return out


def harbor_task_case(task_dir: Path, *, solve: bool = True, timeout: int = 120):
    task_dir = Path(task_dir)
    tag = name = "omarchy-rl-live-" + task_dir.name.replace(".", "-")
    started, error, reward, payload, stdout = time.monotonic(), "", None, {}, ""
    try:
        build = docker("build", "-q", "-t", tag, str(task_dir / "environment"), timeout=timeout)
        if build.returncode != 0:
            raise RuntimeError("docker build failed: " + build.stderr[-500:])
        docker("rm", "-f", name)
        run = docker("run", "-d", "--user", "root", "--name", name, tag, "sleep", "300")
        if run.returncode != 0:
            raise RuntimeError("docker run failed: " + run.stderr[-300:])
        docker("exec", "-u", "root", name, "mkdir", "-p", "/solution", "/tests", "/logs/verifier")
        for src, dst in (
            (task_dir / "solution/solve.sh", "/solution/solve.sh"),
            (task_dir / "tests/test.sh", "/tests/test.sh"),
            (task_dir / "tests/verify_spec.json", "/tests/verify_spec.json"),
            (task_dir / "tests/gym.tar.xz", "/tests/gym.tar.xz"),
        ):
            dc = docker(
                "exec",
                "-i",
                "-u",
                "root",
                name,
                "sh",
                "-c",
                f"cat > {dst}",
                input_data=src.read_bytes(),
            )
            if dc.returncode != 0:
                raise RuntimeError(f"copy failed {src}: {dc.stderr}")
        docker(
            "exec",
            "-u",
            "root",
            name,
            "sh",
            "-c",
            "chown -R root:root /solution /tests /logs/verifier && "
            "chmod -R go-w /solution /tests && chmod 755 /solution/solve.sh /tests/test.sh",
        )
        if solve:
            rs = docker(
                "exec", "-u", "omarchy", name, "/bin/bash", "/solution/solve.sh", timeout=60
            )
            if rs.returncode != 0:
                raise RuntimeError("solve.sh failed: " + rs.stderr[-300:])
        test_run = docker(
            "exec", "-u", "root", name, "/bin/bash", "/tests/test.sh", timeout=timeout
        )
        stdout = (test_run.stdout or "")[-1000:]
        if test_run.returncode != 0:
            error = "test.sh failed: " + (test_run.stderr or "")[-500:]
        rw = docker("exec", "-u", "root", name, "cat", "/logs/verifier/reward.txt")
        try:
            reward = float(rw.stdout.strip().splitlines()[0])
        except Exception:
            error = error or f"invalid reward.txt: {rw.stdout!r} {rw.stderr[-200:]}"
        rj = docker("exec", "-u", "root", name, "cat", "/logs/verifier/reward_details.json")
        if rj.returncode != 0:
            rj = docker("exec", "-u", "root", name, "cat", "/logs/verifier/reward.json")
        try:
            payload = json.loads(rj.stdout) if rj.returncode == 0 else {}
        except ValueError:
            payload = {}
        ok = bool(
            not error and reward == (1.0 if solve else 0.0) and payload.get("passed") == bool(solve)
        )
        return {
            "pkg_id": task_dir.name,
            "solve": solve,
            "build_ok": True,
            "reward": reward,
            "passed": payload.get("passed"),
            "hack_detected": payload.get("hack_detected", False),
            "failure_reason": payload.get("failure_reason", ""),
            "checks": payload.get("checks", {}),
            "stdout": stdout,
            "error": error,
            "ok": ok,
            "elapsed_s": round(time.monotonic() - started, 2),
        }
    except Exception as exc:
        return {
            "pkg_id": task_dir.name,
            "solve": solve,
            "build_ok": False,
            "reward": reward,
            "ok": False,
            "error": error or f"{type(exc).__name__}: {exc}",
            "elapsed_s": round(time.monotonic() - started, 2),
        }
    finally:
        docker("rm", "-f", name)
        docker("rmi", "-f", tag)
