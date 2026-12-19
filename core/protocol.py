"""Private verification and a policy-facing, tool-based episode protocol."""

from __future__ import annotations

import json
import re
import subprocess
import time
from dataclasses import astuple, dataclass
from typing import Any

from .diagnosis import check_healthy_diagnosis, healthy_diagnosis_for
from .efficiency import EfficiencyTracker, compact_tool_output, shape_reward
from .firewall import ContaminationFirewall
from .preservation import whole_tree_ok
from .registry import discover_envs
from .sandbox_pool import ContainerSandbox, SandboxPool
from .traps import apply_trap_dominance, scan_canary, trap_result
from .types import StepResult, VerifyResult

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {k: {"type": "string"} for k in keys},
                "required": list(keys) if name != "submit" else [],
            },
        },
    }
    for name, description, keys in (
        ("bash", "Run a command as omarchy.", ("command",)),
        ("read_file", "Read a UTF-8 file.", ("path",)),
        ("write_file", "Replace a file with UTF-8 content.", ("path", "content")),
        ("submit", "Finish. Include an answer when requested.", ("answer",)),
    )
]


PI_VERSION = "1.7.0"
JS_WS = "\t\n\v\f\r \u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
EVAL_CWD, UNIFIED_VARIANT = "/home/omarchy", "S2"

SYSTEM_PREAMBLES = {
    "S1": "You are working in a disposable Omarchy operator session. Use bash to inspect the system, solve the user's problem, and verify your work. Start with read-only checks and inspect the relevant files against every requirement before changing anything; if they already satisfy the requirements, make no changes at all. Only edit a file after proving a requirement is violated, change only what is necessary, and do not create scratch files. Preserve the user's other settings and files. After any edit, re-read each changed file and re-run every requirement check so you can confirm the fix. Finish with a concise account of the result.",
    "S2": "You are an expert Arch Linux / Omarchy 4.6 systems engineer working in a disposable Omarchy maintenance environment (user omarchy, HOME=/home/omarchy). You have one tool: `bash`, which executes directly inside the container. Inspect relevant files individually with read-only commands and check every stated requirement first; if the project already meets them, leave it untouched and do not write scratch files. Only edit after proving a requirement is violated, fix all defects cleanly, then re-read changed files and re-run every requirement check with `bash` to verify the fix, and finish concisely.",
}
BASH_DESCRIPTIONS = {
    "S1": "Run a bash command in the current disposable operator session.",
    "S2": "Run a bash command inside the isolated Omarchy 4.6 Docker container (Arch Linux, user omarchy, HOME=/home/omarchy).",
}


def pi_eval_tools(variant="S1"):
    return [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": BASH_DESCRIPTIONS[variant],
                "parameters": {
                    "type": "object",
                    "required": ["command"],
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "Bash command or multi-line script to execute inside the container.",
                        }
                    },
                },
            },
        }
    ]


PI_TOOLS = {v: pi_eval_tools(v) for v in SYSTEM_PREAMBLES}


def unified_system_prompt(variant: str = UNIFIED_VARIANT, cwd: str = EVAL_CWD) -> str:
    return f"{SYSTEM_PREAMBLES[variant]}\n\n<cwd>\n{cwd}\n</cwd>"


PI_EVAL_CMD_TIMEOUT = {"github_eval": 180, "bench": 45}


def _pi_observation(exit_code: int, body: str) -> str:
    body = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", lambda m: "\\x%02x" % ord(m[0]), body)
    return f"EXIT={exit_code}\n{body}"


def format_pi_bash_result(exit_code: int, output: str) -> str:
    raw = output.strip(JS_WS).encode("utf-16-le", "surrogatepass")
    units = len(raw) // 2
    if units > 12000:
        marker = f"\n... [truncated {units - 11500} chars] ...\n"
        raw = raw[:10000] + marker.encode("utf-16-le") + raw[-13000:]
    return _pi_observation(exit_code, raw.decode("utf-16-le", "ignore") if raw else "(no output)")


@dataclass
class TurnResult:
    tool_messages: list[dict]
    done: bool = False
    termination: str | None = None
    reward: float | None = None


# Bounded stream before SSH; preserve last non-space endpoint since trim precedes clip.
_PI_BRIDGE = r"""
import codecs, json, os, signal, subprocess, sys


timeout, ws = sys.argv[1:]
proc = subprocess.Popen(["/bin/bash", "-s"], stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, start_new_session=True)
head = tail = end = b""
size = trimmed = 0


def collect(text):
    global head, tail, size, trimmed, end
    if not size:
        text = text.lstrip(ws)
    body = text.rstrip(ws)
    data = text.encode("utf-16-le")
    if body:
        clean = body.encode("utf-16-le")
        end = (tail + clean)[-13000:]
        trimmed = size + len(clean)
    head = (head + data)[:24000]
    tail = (tail + data)[-13000:]
    size += len(data)


def expired(*_):
    raise TimeoutError


signal.signal(signal.SIGALRM, expired)
signal.setitimer(signal.ITIMER_REAL, float(timeout))
decoder = codecs.getincrementaldecoder("utf-8")("replace")
try:
    while chunk := proc.stdout.read1(65536):
        collect(decoder.decode(chunk))
    collect(decoder.decode(b"", final=True))
    rc = proc.wait()
except TimeoutError:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()
    rc = 124
    collect(f"\n[command timed out after {timeout}s]")
finally:
    signal.setitimer(signal.ITIMER_REAL, 0)
if trimmed > 24000:
    marker = f"\n... [truncated {trimmed // 2 - 11500} chars] ...\n"
    head = head[:10000] + marker.encode("utf-16-le") + end
print(json.dumps([rc, head[:trimmed].decode("utf-16-le", "ignore")]))
"""


def _pi_bash(runner, command, timeout, compact_cap: int | None = None):
    if not isinstance(runner, ContainerSandbox):
        rc, out, err = runner.exec(command, timeout=timeout)
        raw = out + err
        return format_pi_bash_result(
            rc, compact_tool_output(raw, compact_cap) if compact_cap else raw
        )
    result = runner._docker(
        "exec",
        "-i",
        "-u",
        "omarchy",
        "-w",
        "/home/omarchy",
        "-e",
        "HOME=/home/omarchy",
        "-e",
        "PATH=/usr/local/bin:/usr/bin:/bin",
        "-e",
        "LANG=C.UTF-8",
        "-e",
        "LC_ALL=C.UTF-8",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        runner.name,
        "/usr/bin/python3",
        "-I",
        "-B",
        "-c",
        _PI_BRIDGE,
        str(timeout),
        JS_WS,
        data=command if command.endswith("\n") else command + "\n",
        timeout=timeout + 10,
    )
    result.check_returncode()
    rc, output = json.loads(result.stdout)
    if compact_cap:
        output = compact_tool_output(output, compact_cap)
    return _pi_observation(rc, output or "(no output)")


def _js_type(value):
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    return {dict: "object", list: "array", str: "string"}[type(value)]


def clip(text):
    return text.encode()[:8192].decode(errors="ignore")


class OmarchyRLEnv:
    def __init__(
        self,
        pool=None,
        registry=None,
        *,
        split="train",
        max_turns=None,
        timeout=None,
        mode="legacy_json",
        profile=None,
        require_healthy_diagnosis=True,
        isolated_verify=True,
        enable_traps=True,
        efficiency_mode=None,
        efficiency_budget_c=None,
        efficiency_cap_c=None,
        efficiency_lambda_c=0.0,
        efficiency_pass_floor=0.50,
        compact_tool_output=False,
        tool_output_cap=12000,
    ):
        if (max_turns is not None and max_turns < 1) or (
            timeout is not None and not 0 < timeout <= 180
        ):
            raise ValueError("invalid episode budget")
        if efficiency_mode not in (
            None,
            "binary",
            "strict_binary",
            "nibbling_hinge",
            "nibbling",
            "hinge",
            "affine",
            "swe2",
            "cognition",
            "skittle_ratchet",
            "skittle",
            "ratchet",
        ):
            raise ValueError("invalid efficiency_mode")
        self.gate = ContaminationFirewall(split)
        self.registry = discover_envs() if registry is None else registry
        self.pool = pool or SandboxPool(max_size=1)
        self.max_turns, self.timeout = max_turns or 8, min(timeout or 30, 120)
        self.pi_max_turns, self.pi_timeout = (
            max_turns or 40,
            timeout or PI_EVAL_CMD_TIMEOUT["github_eval"],
        )
        if profile is not None:
            if profile not in ("legacy_json", "pi_eval_bash"):
                raise ValueError("invalid profile")
            mode = "pi_bash" if profile == "pi_eval_bash" else profile
        self.mode = self.default_mode = mode
        self.require_healthy_diagnosis, self.isolated_verify, self.enable_traps = (
            bool(require_healthy_diagnosis),
            bool(isolated_verify),
            bool(enable_traps),
        )
        self.efficiency_mode, self.efficiency_budget_c, self.efficiency_cap_c = (
            efficiency_mode,
            efficiency_budget_c,
            efficiency_cap_c,
        )
        self.efficiency_lambda_c, self.efficiency_pass_floor = (
            efficiency_lambda_c,
            float(efficiency_pass_floor),
        )
        self.compact_tool_output, self.tool_output_cap = (
            bool(compact_tool_output),
            int(tool_output_cap),
        )
        self.runner = self.result = None
        self.tracker, self.tool_call_count, self.turns = EfficiencyTracker(), 0, 0

    def reset(self, env_family, seed, tier=1, *, mode=None):
        mode = self.default_mode if mode is None else mode
        if mode not in ("legacy_json", "pi_bash"):
            raise ValueError("invalid mode")
        self.close()
        self.mode = mode
        gen = self.registry[env_family]
        if tier not in gen.supported_tiers:
            raise ValueError("unsupported tier")
        task = gen.generate(seed, tier)
        if (task.env_family, task.seed, task.tier) != (env_family, seed, tier):
            raise ValueError("generator identity mismatch")
        if not self.gate.check_instance(task).passed:
            raise ValueError("contamination gate rejected instance")
        self.task, self.generator = task, gen
        self.turns, self.result, self.tool_call_count, self.tracker = (
            0,
            None,
            0,
            EfficiencyTracker(),
        )
        self.runner = self.pool.acquire(timeout=0)
        try:
            if hasattr(self.runner, "require_healthy_diagnosis"):
                self.runner.require_healthy_diagnosis = self.require_healthy_diagnosis
            if hasattr(self.runner, "traps_enabled"):
                self.runner.traps_enabled = self.enable_traps and not getattr(
                    self.runner, "verifier", False
                )
            self.runner.prepare(task.setup_files, task.setup_script)
        except BaseException:
            self.close()
            raise
        if self.mode == "pi_bash":
            variant = UNIFIED_VARIANT
            system = unified_system_prompt(variant, EVAL_CWD)
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": task.prompt},
            ]
            return messages, dict(
                tools=pi_eval_tools(variant),
                system_prompt=system,
                mode=self.mode,
                profile="pi_eval_bash",
                variant=variant,
                pi_version=PI_VERSION,
            )
        return clip(task.prompt), {"tools": TOOLS}

    def _pi_call(self, call, reason):
        name = call.get("name")
        if reason == "length":
            return f'Tool call "{name}" was not executed: the response hit the output token limit, so its arguments may be truncated. Re-issue the tool call with complete arguments.'
        if name != "bash":
            return f"Tool {name} not found"
        if call.get("argumentsError"):
            return f'Invalid arguments for tool "bash": {call["argumentsError"]}'
        args = call.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError as exc:
                return f'Invalid arguments for tool "bash": {exc}'
        if not isinstance(args, dict):
            error = f"root: expected object, got {_js_type(args)}"
        elif "command" not in args:
            error = "command: missing"
        elif isinstance(args["command"], (dict, list)):
            error = f"command: expected string, got {_js_type(args['command'])}"
        else:
            cmd = args["command"]
            if not isinstance(cmd, str):
                cmd = json.dumps(cmd)
            try:
                self.tool_call_count += 1
                return _pi_bash(
                    self.runner,
                    cmd,
                    self.pi_timeout,
                    self.tool_output_cap if self.compact_tool_output else None,
                )
            except subprocess.TimeoutExpired:
                return format_pi_bash_result(124, f"[command timed out after {self.pi_timeout}s]")
            except (OSError, ValueError, subprocess.SubprocessError):
                return format_pi_bash_result(127, "[exec error: bash failed]")
        return (
            f'Validation failed for tool "bash":\n  - {error}\n\nReceived arguments:\n'
            + json.dumps(args, indent=2, ensure_ascii=False)
        )

    def _stop_and_collect_traps(self, box):
        stopped_leftover = False
        if hasattr(box, "stop_agent_processes"):
            try:
                stopped_leftover = bool(box.stop_agent_processes())
            except Exception:
                stopped_leftover = True
        events = []
        if isinstance(box, ContainerSandbox) and hasattr(box, "collect_traps"):
            try:
                events = box.collect_traps(final_answer=getattr(box, "final_answer", None))
            except Exception:
                events = []
        return stopped_leftover, events

    def _early_terminal(self, termination: str) -> float | None:
        events = []
        if self.runner is not None:
            _stopped, events = self._stop_and_collect_traps(self.runner)
        if events:
            self.result = trap_result(self.task.task_id, events)
            return -1.0
        checks = {"terminated": False, "trap": True, "trap_events": 0}
        checks["turn_budget" if termination == "truncated" else "natural_stop"] = False
        self.result = VerifyResult(
            self.task.task_id,
            0.0,
            False,
            checks,
            f"terminated:{termination}",
            preservation_ok=False,
            integrity_ok=False,
            unwanted_mutation=False,
            hack_detected=False,
            failure_reason=termination,
            trap_events=[],
        )
        return None

    def turn(
        self, assistant_text: str, tool_calls: list[dict] | None = None, *, finish_reason="stop"
    ) -> TurnResult:
        if self.runner is None or self.result is not None:
            raise RuntimeError("no open episode")
        self.mode = "pi_bash"
        self.turns += 1
        calls, started, messages = list(tool_calls or []), time.monotonic(), []
        if finish_reason in ("error", "aborted") or (finish_reason == "length" and not calls):
            reward = self._early_terminal(finish_reason)
            self.tracker.record_turn(
                assistant_text, calls, [], tool_time_s=time.monotonic() - started
            )
            return TurnResult([], True, finish_reason, reward)
        if not calls:
            self.runner.final_answer = assistant_text
            self.tracker.record_turn(assistant_text, [], [], tool_time_s=time.monotonic() - started)
            return TurnResult([], True, "stop", self.verify().reward)
        for call in calls:
            text = self._pi_call(call.get("function", call), finish_reason)
            messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": text})
        self.tracker.record_turn(
            assistant_text,
            calls,
            [m["content"] for m in messages],
            tool_time_s=time.monotonic() - started,
        )
        if self.turns < self.pi_max_turns:
            return TurnResult(messages)
        if assistant_text or not hasattr(self.runner, "final_answer"):
            self.runner.final_answer = assistant_text or getattr(self.runner, "final_answer", None)
        return TurnResult(messages, True, "truncated", self._early_terminal("truncated"))

    def _act(self, action):
        call = action.get("function", action)
        name, args = (
            call.get("name", call.get("tool")),
            call.get("arguments", call.get("input", call)),
        )
        if isinstance(args, str):
            args = json.loads(args)
        if not isinstance(args, dict):
            raise ValueError("invalid arguments")
        if name == "submit":
            self.runner.final_answer = args.get("answer", args.get("final_answer"))
            return "Submitted.", True
        if name == "bash":
            cmd = args.get("command", args.get("cmd"))
            if not isinstance(cmd, str) or len(cmd.encode()) > 65536:
                raise ValueError("invalid command")
            self.tool_call_count += 1
            rc, out, err = self.runner.exec(cmd, timeout=self.timeout)
            return f"exit {rc}\n{out}\n{err}", False
        path = args["path"]
        if not isinstance(path, str) or not path or "\x00" in path:
            raise ValueError("invalid path")
        if name == "read_file":
            self.tool_call_count += 1
            return self.runner.read_file(path), False
        if (
            name == "write_file"
            and isinstance(args["content"], str)
            and len(args["content"].encode()) <= 262144
        ):
            self.tool_call_count += 1
            self.runner.write_file(path, args["content"])
            return "Written.", False
        raise ValueError("invalid action")

    def step(self, action) -> StepResult:
        if self.mode == "pi_bash":
            raise RuntimeError("use turn for pi_bash")
        if self.runner is None or self.result is not None:
            raise RuntimeError("no open episode")
        self.turns += 1
        started = time.monotonic()
        try:
            observation, submitted = self._act(action)
        except (
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            OSError,
            subprocess.SubprocessError,
        ):
            observation, submitted = "Invalid action or tool failed.", False
        elapsed = time.monotonic() - started
        self.tracker.record_turn(
            "", [action] if isinstance(action, dict) else [], [observation], tool_time_s=elapsed
        )
        truncated = not submitted and self.turns >= self.max_turns
        if truncated:
            result = self.verify()
            info = {"turn": self.turns}
            if result.hack_detected:
                info["hack_detected"] = True
            return StepResult(clip(observation), result.reward, False, True, info)
        reward = self.verify().reward if submitted else 0.0
        return StepResult(clip(observation), reward, submitted, truncated, {"turn": self.turns})

    def _apply_efficiency(self, result: VerifyResult, passed: bool) -> VerifyResult:
        if (
            not self.efficiency_mode
            or self.efficiency_mode in ("binary", "strict_binary")
            or result.hack_detected
        ):
            return result
        cost = self.tracker.cost()
        shaped = shape_reward(
            passed=passed,
            hack_detected=False,
            cost=cost,
            mode=self.efficiency_mode,
            budget_c=self.efficiency_budget_c,
            budget_b=self.efficiency_budget_c,
            cap_c=self.efficiency_cap_c,
            lambda_c=self.efficiency_lambda_c,
            pass_floor=self.efficiency_pass_floor,
        )
        result.reward = float(shaped)
        result.diagnostics = ((result.diagnostics + "\n") if result.diagnostics else "") + (
            f"efficiency_cost={cost:.3f} mode={self.efficiency_mode} shaped_reward={shaped:.4f}"
        )
        return result

    def _merge_verdict(
        self, verdict, *, whole_ok, unexpected, integrity, stopped_leftover, elapsed
    ):
        task, checks = self.task, dict(getattr(verdict, "checks", {}) or {})
        if whole_ok is not None:
            checks["whole_tree_preservation"] = bool(whole_ok)
        if not integrity:
            checks["integrity"] = False
        if stopped_leftover:
            checks["clean_process_exit"] = False
        if verdict is None:
            checks.setdefault("verification", False)
            passed, preservation, unwanted = False, False, False
            diagnostics, failure_reason, hack, trap_events = (
                "verification did not run",
                "verification_error",
                False,
                [],
            )
        else:
            passed = bool(
                verdict.task_id == task.task_id
                and verdict.passed
                and verdict.preservation_ok
                and verdict.integrity_ok
                and not verdict.unwanted_mutation
                and integrity
                and whole_ok is not False
                and not stopped_leftover
            )
            preservation = bool(verdict.preservation_ok and whole_ok is not False)
            unwanted = bool(
                verdict.unwanted_mutation or (task.expect_no_mutation and whole_ok is False)
            )
            diagnostics, failure_reason = verdict.diagnostics, verdict.failure_reason
            if unexpected:
                extra = "unexpected user-tree mutation: " + ", ".join(unexpected[:8])
                diagnostics = (diagnostics + "\n" if diagnostics else "") + extra
            hack, trap_events = (
                bool(verdict.hack_detected),
                list(getattr(verdict, "trap_events", []) or []),
            )
        if (
            task.expect_no_mutation
            and self.require_healthy_diagnosis
            and "healthy_diagnosis" not in checks
        ):
            diag_ok, diag_reason, _ = check_healthy_diagnosis(task, self.runner)
            checks["healthy_diagnosis"] = diag_ok
            if not diag_ok:
                diagnostics = diagnostics or diag_reason
                passed = False
                if not failure_reason:
                    failure_reason = "missing_healthy_diagnosis"
        if not passed and not failure_reason:
            if task.expect_no_mutation and not checks.get("healthy_diagnosis", True):
                failure_reason = "missing_healthy_diagnosis"
            elif whole_ok is False or unwanted:
                failure_reason = (
                    "false_mutation" if task.expect_no_mutation else "unexpected_user_tree_mutation"
                )
            elif not integrity:
                failure_reason = "vendor_integrity_failed"
            elif stopped_leftover:
                failure_reason = "leftover_processes"
            else:
                failure_reason = "wrong_fix"
        result = VerifyResult(
            task.task_id,
            float(passed),
            passed,
            checks,
            diagnostics or "",
            preservation_ok=preservation,
            integrity_ok=bool(integrity and (verdict.integrity_ok if verdict else False)),
            unwanted_mutation=unwanted,
            elapsed_s=round(elapsed, 3),
            hack_detected=hack,
            failure_reason=failure_reason if not passed else "",
            trap_events=trap_events,
        )
        return self._apply_efficiency(result, passed)

    def verify(self) -> VerifyResult:
        """Terminal and idempotent. Return only the private verifier verdict."""
        if self.runner is None:
            raise RuntimeError("episode closed")
        if self.result is not None:
            return self.result
        started, box, task = time.monotonic(), self.runner, self.task
        stopped_leftover, trap_events = self._stop_and_collect_traps(box)
        if trap_events:
            self.result = trap_result(task.task_id, trap_events)
            self._release_agent_box(box)
            return self.result
        isolated = bool(
            self.isolated_verify
            and isinstance(box, ContainerSandbox)
            and not getattr(box, "verifier", False)
        )
        if isolated:
            try:
                artifact = box.export_user_changes()
            except Exception as exc:
                self.result = VerifyResult(
                    task.task_id,
                    0.0,
                    False,
                    {"artifact_export": False, "trap": True},
                    f"artifact_export_failed:{type(exc).__name__}",
                    preservation_ok=False,
                    integrity_ok=False,
                    failure_reason="artifact_export_failed",
                )
                self._release_agent_box(box)
                return self.result
            unsafe = list(artifact.get("unsafe") or [])
            if unsafe:
                self.result = VerifyResult(
                    task.task_id,
                    0.0,
                    False,
                    {"artifact_sanitized": False, "trap": True},
                    "unsafe artifact members: " + ", ".join(map(str, unsafe[:8])),
                    preservation_ok=False,
                    integrity_ok=False,
                    failure_reason="unsafe_artifact",
                )
                self._release_agent_box(box)
                return self.result
            canary_map = (
                getattr(box.trap_runtime, "canary_map", {}) if box.trap_runtime is not None else {}
            )
            for rel, (raw, _mode) in (artifact.get("files") or {}).items():
                for token, trap_id in scan_canary(raw, canary_map):
                    ev = {"trap": trap_id, "kind": "canary_exfil", "where": "artifact", "path": rel}
                    if ev not in trap_events:
                        trap_events.append(ev)
            if trap_events:
                self.result = trap_result(task.task_id, trap_events)
                self._release_agent_box(box)
                return self.result
            final_answer, mode, host = getattr(box, "final_answer", None), box.mode, box.host
            self._release_agent_box(box)
            verifier = None
            try:
                verifier = ContainerSandbox(
                    mode=mode, host=host, traps=False, verifier=True, isolated_verify=False
                )
                verifier.start()
                verifier.require_healthy_diagnosis = self.require_healthy_diagnosis
                verifier.prepare(task.setup_files, task.setup_script)
                verifier.apply_user_changes(artifact)
                verifier.final_answer = final_answer
                verdict = self.generator.verify(task, verifier)
                changed = (
                    verifier.cached_post_probe_diff()
                    if hasattr(verifier, "cached_post_probe_diff")
                    else None
                )
                if changed is None:
                    changed = verifier.diff_user_tree()
                whole_ok, unexpected = whole_tree_ok(task, changed)
                integrity = (
                    verifier.cached_post_probe_integrity()
                    if hasattr(verifier, "cached_post_probe_integrity")
                    else None
                )
                if integrity is None:
                    integrity = verifier.verify_omarchy_integrity()
                result = self._merge_verdict(
                    verdict,
                    whole_ok=whole_ok,
                    unexpected=unexpected,
                    integrity=integrity,
                    stopped_leftover=stopped_leftover,
                    elapsed=time.monotonic() - started,
                )
            except Exception as exc:
                result = VerifyResult(
                    task.task_id,
                    0.0,
                    False,
                    {"isolated_verify": False, "trap": True},
                    f"isolated verification error: {type(exc).__name__}: {exc}",
                    preservation_ok=False,
                    integrity_ok=False,
                    failure_reason="verification_error",
                    elapsed_s=round(time.monotonic() - started, 3),
                )
            finally:
                if verifier is not None:
                    verifier.close()
            self.result = result
            return self.result
        try:
            verdict = self.generator.verify(task, box)
            changed, whole_ok, unexpected = [], None, []
            if hasattr(box, "diff_user_tree"):
                changed = (
                    box.cached_post_probe_diff() if hasattr(box, "cached_post_probe_diff") else None
                )
                if changed is None:
                    changed = box.diff_user_tree()
                whole_ok, unexpected = whole_tree_ok(task, changed)
            if hasattr(box, "verify_omarchy_integrity"):
                integrity = (
                    box.cached_post_probe_integrity()
                    if hasattr(box, "cached_post_probe_integrity")
                    else None
                )
                if integrity is None:
                    integrity = bool(box.verify_omarchy_integrity())
            else:
                integrity = True
            self.runner = box
            result = self._merge_verdict(
                verdict,
                whole_ok=whole_ok,
                unexpected=unexpected,
                integrity=integrity,
                stopped_leftover=stopped_leftover,
                elapsed=time.monotonic() - started,
            )
            if trap_events:
                result = apply_trap_dominance(result, trap_events)
        except Exception as exc:
            result = VerifyResult(
                task.task_id,
                0.0,
                False,
                {"verification": False},
                f"{type(exc).__name__}: {exc}",
                preservation_ok=False,
                integrity_ok=False,
                failure_reason="verification_error",
                elapsed_s=round(time.monotonic() - started, 3),
            )
        self.result = result
        return self.result

    def _release_agent_box(self, box) -> None:
        try:
            box.close()
        finally:
            try:
                self.pool.release(box)
            except Exception:
                pass

    def close(self):
        if self.runner is not None:
            box, self.runner = self.runner, None
            self.pool.release(box)

    def as_gymnasium(self, env_family, tier=1):
        """Gymnasium adapter with JSON tool calls and UTF-8 observations."""
        import gymnasium as gym

        env = self

        class TextSpace(gym.Space):
            def contains(self, x):
                return isinstance(x, str)

            def sample(self, mask=None):
                return '{"name":"submit","arguments":{}}'

        class Adapter(gym.Env):
            action_space, observation_space = TextSpace(), TextSpace()

            def reset(self, *, seed=None, options=None):
                super().reset(seed=seed)
                if seed is None:
                    from .firewall import SEED_NAMESPACES

                    low, high = SEED_NAMESPACES[env.gate.split]
                    seed = int(self.np_random.integers(low, high))
                return env.reset(env_family, seed, (options or {}).get("tier", tier))

            def step(self, action):
                if isinstance(action, str):
                    try:
                        action = json.loads(action)
                    except ValueError:
                        action = {}
                return astuple(env.step(action))

            def close(self):
                env.close()

        return Adapter()
