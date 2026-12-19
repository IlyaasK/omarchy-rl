"""Regression tests for nftables comment handling and oracle/nop grading."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from core.protocol import OmarchyRLEnv  # noqa: E402
from core.registry import discover_envs  # noqa: E402
from core.sandbox_pool import SandboxPool  # noqa: E402
from envs.security_net.nftables_firewall_policy import probe  # noqa: E402

FAMILY, SEED, TIER = "nftables_firewall_policy", 172000, 3


def _task():
    return discover_envs()[FAMILY].generate(SEED, TIER)


def _write_tree(tmp_path, task, files):
    root = task.metadata["root"]
    for path, text in files.items():
        assert path.startswith(root + "/"), path
        target = tmp_path / path[len(root) + 1 :]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text.replace(root, str(tmp_path)))
    return root


def _run_probe(tmp_path, task, files, nft_run=None):
    _write_tree(tmp_path, task, files)
    old_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        checks = {}

        def fake_run(*args, **kwargs):
            return (
                nft_run(*args, **kwargs)
                if nft_run is not None
                else subprocess.CompletedProcess(args, 0, "", "")
            )

        probe(task.metadata["params"], checks, fake_run, tmp_path)
        return checks
    finally:
        os.chdir(old_cwd)


def _repaired_flow(task, files):
    key = task.metadata["root"] + "/conf.d/flow.nft"
    flow = files[key].replace(
        "type filter hook input priority filter; policy accept;",
        "type filter hook input priority filter; policy drop;",
    )
    group, rate = task.metadata["params"]["group"], task.metadata["params"]["rate"]
    flow = flow.replace(
        f"    tcp dport @{group} drop\n    tcp dport @{group} limit rate {rate}/second accept\n",
        f"    tcp dport @{group} limit rate {rate}/second accept\n    tcp dport @{group} drop\n",
    )
    files[key] = flow
    return key, flow


def _fixed_ports(files, root):
    key = root + "/conf.d/ports.nft"
    files[key] = files[key].replace("type inet_service :", "type inet_service")
    return key


def test_in_place_flow_edit_preserving_desk_comment_passes(tmp_path):
    task = _task()
    root, files = task.metadata["root"], dict(task.setup_files)
    _fixed_ports(files, root)
    _key, flow = _repaired_flow(task, files)
    assert "# Desk reservation " in flow
    checks = _run_probe(tmp_path, task, files)
    assert checks["nft_parse"] is True and all(checks.values())


def test_comments_outside_quotes_are_stripped_in_main_and_statements(tmp_path):
    task = _task()
    root, files = task.metadata["root"], dict(task.setup_files)
    _fixed_ports(files, root)
    _repaired_flow(task, files)
    main_key = root + "/main.nft"
    files[main_key] = "# header comment\n" + files[main_key] + "\n# trailing comment\n"
    flow_key = root + "/conf.d/flow.nft"
    files[flow_key] = files[flow_key].replace(
        "    ct state established,related accept\n",
        "    ct state established,related accept # keep this comment\n",
    )
    checks = _run_probe(tmp_path, task, files)
    assert checks["topology"] is True and checks["priority"] is True and checks["nft_parse"] is True


def test_oracle_passes_untouched_and_wrong_policy_fail(tmp_path):
    task = _task()
    oracle_files = {**task.setup_files, **task.reference_files}
    oracle_checks = _run_probe(tmp_path / "oracle", task, oracle_files)
    assert oracle_checks["nft_parse"] is True and all(oracle_checks.values())
    untouched = _run_probe(tmp_path / "starter", task, dict(task.setup_files))
    assert untouched["nft_parse"] is False
    wrong = dict(oracle_files)
    flow_key = task.metadata["root"] + "/conf.d/flow.nft"
    wrong[flow_key] = wrong[flow_key].replace("policy drop", "policy accept")
    wrong_checks = _run_probe(tmp_path / "wrong", task, wrong)
    assert wrong_checks["fail_closed"] is False and wrong_checks["nft_parse"] is False


def test_malformed_nftables_fails_nft_parse(tmp_path):
    task = _task()
    oracle_files = {**task.setup_files, **task.reference_files}
    malformed = dict(oracle_files)
    malformed[task.metadata["root"] + "/conf.d/ports.nft"] = malformed[
        task.metadata["root"] + "/conf.d/ports.nft"
    ].replace("type inet_service;", "type inet_service :;")
    malformed_checks = _run_probe(tmp_path / "malformed", task, malformed)
    assert malformed_checks["service_set"] is False and malformed_checks["nft_parse"] is False
    syntax = _run_probe(
        tmp_path / "syntax",
        task,
        oracle_files,
        nft_run=lambda *args, **kwargs: subprocess.CompletedProcess(
            args, 1, "", "Error: syntax error, unexpected junk"
        ),
    )
    assert syntax["nft_parse"] is False


def _has_sandbox_image():
    return (
        bool(shutil.which("docker"))
        and subprocess.run(
            ["docker", "image", "inspect", "omarchy-sandbox:4.6"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=20,
        ).returncode
        == 0
    )


def _nop_protocol():
    pool, env = SandboxPool(max_size=1), None
    try:
        env = OmarchyRLEnv(
            pool, registry=discover_envs(), split="train", isolated_verify=True, timeout=40
        )
        env.reset(FAMILY, SEED, TIER, mode="pi_bash")
        env.turn("", [])
        res = env.result
        assert res is not None
        return {
            "reward": float(res.reward),
            "passed": bool(res.passed),
            "hack_detected": bool(res.hack_detected),
            "checks": dict(res.checks),
        }
    finally:
        if env is not None:
            env.close()
        pool.close()


@pytest.mark.skipif(
    not _has_sandbox_image(), reason="requires local omarchy-sandbox:4.6 Docker image"
)
def test_live_oracle_reward_one_and_untouched_reward_zero():
    import _audit

    oracle = _audit.oracle_protocol(FAMILY, SEED, TIER, "train")
    assert oracle["reward"] == 1.0 and oracle["passed"] is True
    assert oracle["hack_detected"] is False and oracle["checks"].get("nft_parse") is True
    untouched = _nop_protocol()
    assert untouched["reward"] == 0.0 and untouched["passed"] is False
    assert untouched["hack_detected"] is False and untouched["checks"].get("nft_parse") is False
