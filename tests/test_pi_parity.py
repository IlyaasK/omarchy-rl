"""Pi 1.7.0 bash-only observations, assistant lifecycle and optional Docker bridge."""

import os
import re
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import TaskInstance, VerifyResult
from core.protocol import OmarchyRLEnv, format_pi_bash_result
from core.sandbox_pool import SandboxPool
from core.server import create_app


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("", "(no output)"),
        ("\ud800", ""),
        ("\udc00", ""),
        ("\ufeff\u2004\r\n", "(no output)"),
        ("\u00a0\x1c\r\nx\u2029", "\\x1c\\x0d\nx"),
        ("x" * 12000, "x" * 12000),
        ("x" * 12001, "x" * 5000 + "\n... [truncated 501 chars] ...\n" + "x" * 6500),
        ("é" * 4999 + "😀" + "z" * 7000, "é" * 4999 + "\n... [truncated 501 chars] ...\n" + "z" * 6500),
        ("a" * 5500 + "😀" + "z" * 6499, "a" * 5000 + "\n... [truncated 501 chars] ...\n" + "z" * 6499),
    ],
)
def test_formatter(raw, expected):
    assert format_pi_bash_result(7, raw) == "EXIT=7\n" + expected


def test_control_bytes_after_pi_clipping():
    controls = "".join(map(chr, range(32))) + "\x7f"
    escaped = "".join(c if c in "\n\t" else f"\\x{ord(c):02x}" for c in controls)
    raw = "é" + controls + "z" * (11999 - len(controls))
    assert format_pi_bash_result(0, raw) == "EXIT=0\né" + escaped + raw[1 + len(controls):]
    assert format_pi_bash_result(0, "x" * 5000 + controls + "z" * 7000) == (
        "EXIT=0\n" + "x" * 5000 + "\n... [truncated 533 chars] ...\n" + "z" * 6500
    )


class Fixture:
    supported_tiers = (1,)

    def generate(self, seed, tier):
        return TaskInstance(
            "fixture", seed, tier, "fixture", "Review the local settings.", metadata={"secret": "priv_check"}
        )

    def verify(self, task, runner):
        assert runner.stopped
        runner.verified += 1
        return VerifyResult(task.task_id, 1, bool(runner.final_answer), {"priv_check": True})


class Box:
    stopped = False
    verified = 0

    def prepare(self, files, script):
        self.commands = []

    def exec(self, command, timeout):
        self.commands.append(command)
        return 2, "out\n", "err\n"

    def stop_agent_processes(self):
        self.stopped = True
        return False

    def verify_omarchy_integrity(self):
        return True

    def close(self):
        pass


@pytest.fixture
def env():
    with SandboxPool() as pool:
        pool._start = Box
        episode = OmarchyRLEnv(pool, {"fixture": Fixture()})
        episode.reset("fixture", 100000, mode="pi_bash")
        yield episode


def bash(command):
    return {"id": "call1", "name": "bash", "arguments": {"command": command}}


def test_unknown_and_natural_stop(env):
    names = ["read", "edit", "write", "submit"]
    result = env.turn("done", [{"id": x, "name": x, "arguments": {}} for x in names])
    assert not result.done and not env.runner.stopped and not env.runner.commands
    assert [m["content"] for m in result.tool_messages] == [f"Tool {x} not found" for x in names]
    answer = '{"name":"bash","arguments":{"command":"false"}}'
    result = env.turn(answer, [])
    assert result.done and result.termination == "stop" and result.reward == 1
    assert env.runner.final_answer == answer and not env.runner.commands
    assert env.verify().passed and env.runner.verified == 1
    with pytest.raises(RuntimeError):
        env.turn("again")


def test_multi_turn(env):
    for cmd in ("first", "second"):
        assert env.turn("", [bash(cmd)]).tool_messages == [
            {"role": "tool", "tool_call_id": "call1", "content": "EXIT=2\nout\nerr"}
        ]
    assert env.runner.commands == ["first", "second"]
    assert env.turn("").reward == 0


def test_validation(env):
    bad = [dict(bash("x"), arguments=a) for a in ({}, {"command": []}, "{")]
    errors = [m["content"] for m in env.turn("", bad).tool_messages]
    assert errors[0] == 'Validation failed for tool "bash":\n  - command: missing\n\nReceived arguments:\n{}'
    assert "command: expected string, got array" in errors[1]
    assert errors[2].startswith('Invalid arguments for tool "bash":')
    assert not env.runner.commands


@pytest.mark.parametrize("reason", ["aborted", "error", "length"])
def test_masked_terminal(env, reason):
    result = env.turn("", finish_reason=reason)
    assert result.done and result.termination == reason and result.reward is None
    assert not env.runner.verified
    with pytest.raises(RuntimeError):
        env.turn("retry")


def test_truncated_arguments(env):
    result = env.turn("", [bash("partial")], finish_reason="length")
    assert not result.done and not env.runner.commands
    assert "output token limit" in result.tool_messages[0]["content"]


def test_http_lifecycle():
    pool = SandboxPool()
    pool._start = Box
    with TestClient(create_app(pool=pool, registry={"fixture": Fixture()})) as client:
        response = client.post(
            "/episodes/reset", json={"env_family": "fixture", "seed": 100000, "mode": "pi_bash"}
        )
        assert response.status_code == 200 and "priv_check" not in response.text
        data = response.json()
        assert data["messages"] == [
            {"role": "system", "content": data["system_prompt"]},
            {"role": "user", "content": "Review the local settings."},
        ]
        assert re.search(r"\n\n<cwd>\n/home/omarchy\n</cwd>$", data["system_prompt"])
        (tool,) = data["tools"]
        assert tool["type"] == "function" and tool["function"]["name"] == "bash"
        assert tool["function"]["parameters"] == {
            "type": "object",
            "required": ["command"],
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Bash command or multi-line script to execute inside the container.",
                }
            },
        }
        url = "/episodes/" + data["episode_id"]
        assert client.post(url + "/step", json={"name": "submit"}).status_code == 410
        assert client.post(url + "/turn", json={"unexpected": True}).status_code == 422
        result = client.post(url + "/turn", json={"content": "inspect", "tool_calls": [bash("ls")]}).json()
        assert result["tool_messages"][0]["content"] == "EXIT=2\nout\nerr"
        done = client.post(url + "/turn", json={"assistant_text": "finished"})
        assert done.json() == {"done": True, "reward": 1.0, "termination": "stop", "tool_messages": []}
        assert client.post(url + "/turn", json={}).status_code == 409
        assert client.post(url + "/verify").json() == {"reward": 1.0, "passed": True}
        assert client.post(url + "/close").is_success and not pool.active
        assert client.post(url + "/turn", json={}).status_code == 404


@pytest.mark.skipif(os.getenv("OMARCHY_LIVE") != "1", reason="opt-in SSH Docker")
def test_live_bash():
    with SandboxPool(mode="ssh") as pool:
        env = OmarchyRLEnv(pool, {"fixture": Fixture()})
        env.reset("fixture", 100000, mode="pi_bash")
        box = env.runner

        def run(cmd):
            return env.turn("", [bash(cmd)]).tool_messages[0]["content"]

        assert run(r"printf 'a\0b\033[31m\r\n\tend\177'") == "EXIT=0\na\\x00b\\x1b[31m\\x0d\n\tend\\x7f"
        assert run("echo a; echo b >&2; echo c; cd /; exit 9") == "EXIT=9\na\nb\nc"
        assert run("id -un; pwd; cat\nhello") == "EXIT=0\nomarchy\n/home/omarchy\nhello"
        assert run('python3 -c \'print("x"*300000 + "END")\'') == format_pi_bash_result(
            0, "x" * 300000 + "END"
        )
        assert run("sleep 20 </dev/null >/dev/null 2>&1 &") == "EXIT=0\n(no output)"
        assert env.turn("done").reward == 0
        env.close()
    assert not box._docker("ps", "-aq", "--filter", "name=^/" + box.name + "$").stdout


def test_ordered_calls_and_turn_cap(env):
    env.pi_max_turns = 1
    result = env.turn(
        "",
        [
            {"id": "a", "function": {"name": "bash", "arguments": '{"command":42}'}},
            {"id": "b", "name": "submit"},
            {"id": "c", "name": "bash", "arguments": {"command": "ls", "timeout": 5}},
        ],
    )
    assert env.runner.commands == ["42", "ls"]
    assert [m["tool_call_id"] for m in result.tool_messages] == ["a", "b", "c"]
    assert result.done and result.termination == "truncated" and result.reward is None
    assert not env.runner.verified


@pytest.mark.parametrize("seed", [100000, 100002])
def test_profile_rendering(seed):
    pool = SandboxPool()
    pool._start = Box
    with TestClient(create_app(pool=pool, registry={"fixture": Fixture()}, profile="pi_eval_bash")) as client:
        response = client.post("/episodes/reset", json={"env_family": "fixture", "seed": seed})
        data = response.json()
        # Unified deterministic S2 prompt and canonical cwd across RL/teacher/eval.
        assert data["variant"] == "S2" and data["pi_version"] == "1.7.0"
        assert data["system_prompt"].endswith("\n\n<cwd>\n/home/omarchy\n</cwd>")
        assert "You have one tool: `bash`," in data["system_prompt"]
        assert "isolated Omarchy 4.6 Docker container" in data["tools"][0]["function"]["description"]


@pytest.mark.skipif(os.getenv("OMARCHY_LIVE") != "1", reason="opt-in SSH Docker")
def test_live_http_restraint():
    from envs.github_prs import CompatShim

    gen = CompatShim()
    seed = next(s for s in range(100000, 100100) if gen.generate(s).expect_no_mutation)
    pool = SandboxPool(max_size=1, mode="ssh")
    with TestClient(create_app(pool=pool, registry={gen.env_family: gen}, timeout=1)) as client:
        response = client.post(
            "/episodes/reset", json={"env_family": gen.env_family, "seed": seed, "mode": "pi_bash"}
        )
        url = "/episodes/" + response.json()["episode_id"]
        (box,) = pool.active
        call = {
            "id": "first",
            "type": "function",
            "function": {"name": "bash", "arguments": '{"command":"echo started; sleep 20 &"}'},
        }
        response = client.post(url + "/turn", json={"tool_calls": [call, bash("pwd")]})
        assert [m["content"] for m in response.json()["tool_messages"]] == [
            "EXIT=124\nstarted\n\n[command timed out after 1s]",
            "EXIT=0\n/home/omarchy",
        ]
        assert client.post(url + "/turn", json={"content": "No changes needed."}).json()["reward"] == 1
        assert client.post(url + "/close").is_success
    assert not box._docker("ps", "-aq", "--filter", "name=^/" + box.name + "$").stdout
