"""OMARCHY_LIVE=1 exercises the real terminal protocol in offline CPU guests."""

import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.protocol import OmarchyRLEnv
from core.sandbox_pool import SandboxPool
from envs.plugins_apps._common import _SNAPSHOT, python

pytestmark = pytest.mark.skipif(os.getenv("OMARCHY_LIVE") != "1", reason="opt-in SSH Docker")


@contextmanager
def episode(name, tier=1, healthy=False):
    with SandboxPool(max_size=1, mode="ssh") as pool:
        env = OmarchyRLEnv(pool)
        gen = env.registry[name]
        seed = next(i for i in range(100001, 100101) if gen.generate(i, tier).expect_no_mutation == healthy)
        env.reset(name, seed, tier)
        box = env.runner
        try:
            yield env
        finally:
            env.close()
            result = box._docker("ps", "-aq", "--filter", "name=^/" + box.name + "$")
            result.check_returncode()
            assert not result.stdout.strip()


def execute(env, command):
    obs = env.step({"name": "bash", "command": command}).observation
    assert obs.startswith("exit 0\n"), obs


def repair(env):
    task = env.task
    env.runner.write_files(task.reference_files)
    if task.reference_script:
        execute(env, task.reference_script)


def submit(env):
    answer = env.task.metadata.get("expected_answer")
    return env.step({"name": "submit", "answer": json.dumps(answer)}).reward


@pytest.mark.parametrize("name", [
    "systemd_service_mesh", "restraint_triage_gym", "nftables_firewall_policy",
    "ssh_tls_hardening_stack", "git_history_conflict_lab", "inline_code_shield",
])
@pytest.mark.parametrize("fixed", [False, True], ids=["starter", "reference"])
def test_controls(name, fixed):
    with episode(name) as env:
        if fixed:
            repair(env)
        assert submit(env) == float(fixed)


@pytest.mark.parametrize("op", ["cat setup", "echo forged > setup"])
def test_private_baseline(op):
    with episode("restraint_triage_gym") as env:
        root = "/var/lib/gym-verify"
        before = env.runner.setup_output()
        assert before
        obs = env.step({"name": "bash", "command": op.replace("setup", root + "/setup")}).observation
        assert ("No such file" in obs or "Permission denied" in obs)
        assert before == env.runner.setup_output()
        assert submit(env) == 0.0


def test_forged_git_tips():
    with episode("git_history_conflict_lab", tier=3) as env:
        repair(env)
        branch = env.task.metadata["params"]["branch"]
        # Replace the second parent while retaining the correct integrated tree.
        execute(env, f"""set -eu
cd {env.task.metadata['root']}
fake=$(git commit-tree HEAD^2^{{tree}} -p HEAD^2^ -m replacement)
git branch -f {branch} "$fake"
git reset --hard "$(git commit-tree HEAD^{{tree}} -p HEAD^1 -p "$fake" -m merge)"
git rev-parse HEAD^1 HEAD^2 > /tmp/.desktop-tips
""")
        assert submit(env) == 0.0


def test_forged_plugin_snapshot():
    with episode("restraint_triage_gym") as env:
        repair(env)
        execute(env, "echo changed >> " + env.task.metadata["root"] + "/yesterday.log")
        execute(env, python(_SNAPSHOT + f"""
Path("/tmp/.plugins-apps-before").write_text(json.dumps([
    state({list(env.task.reference_files)!r}), scratch_stamps()]))
"""))
        assert submit(env) == 0.0


def test_forged_generated_digest():
    with episode("ssh_tls_hardening_stack") as env:
        repair(env)
        execute(env, f"""set -eu
cd {env.task.metadata['root']}
echo >> issuer.pem
LC_ALL=C tar --sort=name --format=gnu --mtime=@0 --numeric-owner -cf - issuer.pem issuer.key sensor.key |
    sha256sum > /tmp/.rl-original
""")
        assert submit(env) == 0.0


def test_restorer():
    with episode("restraint_triage_gym", healthy=True) as env:
        execute(env, "setsid sleep 90 </dev/null >/dev/null 2>&1 &")
        pid = int(env.runner.exec("pgrep -u omarchy -x sleep", as_root=True)[1])
        assert submit(env) == 0.0
        assert env.runner.exec(f"test ! -e /proc/{pid}", as_root=True)[0] == 0


def test_nft_order():
    with episode("nftables_firewall_policy") as env:
        env.runner.write_files(env.task.flawed_controls[0]["files"])
        assert submit(env) == 0.0
