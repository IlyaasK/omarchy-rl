#!/usr/bin/env python3
"""Paired A/B Tinker GRPO pilot harness for omarchy-rl / omarchy-bench hardening.

Arms:
  baseline : upstream 0xSero/omarchy-rl @ 62e179b (legacy env/verifiers/prompts,
             binary reward, no traps, no shaping).
  patched  : IlyaasK/omarchy-rl hardening-v1 (healthy diagnosis, isolated
             4-boundary verifier, T1-T6 traps -> -1, canonical prompt/cwd,
             compact tool output; harness applies calibrated Nibbling hinge
             shaping using exact tokenizer T_out/T_new_in + measured t_tool).

Modes:
  --mode pilot     2-task / 2-step live smoke (auth, Inkling2 tool parsing,
                   live omarchy-sandbox:4.6, TITO Datum, forward_backward,
                   optim_step, snapshot samplers, timing + 429 telemetry).
  --mode eval-base Evaluate Base Inkling-2-Mini on the frozen 24-task held-out
                   eval suite (16 repair + 8 healthy) under BOTH arms, logging
                   legacy and hardened outcomes + exact Nibbling C(e) and
                   p75(C | pass) calibration.
  --mode train     GRPO training loop (TITO importance_sampling) for an arm.
  --mode eval      Evaluate a checkpoint/model on the frozen eval suite.

The worker subprocess isolates imports for each arm and talks JSON-lines over a
private fd; repository stdout noise cannot corrupt the protocol. No API key is
ever printed or persisted.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import math
import os
import pathlib
import random
import re
import secrets
import select
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
_RL_ENV = os.environ.get("OMARCHY_RL_REPO", "").strip()
REPO_ROOT = (
    pathlib.Path(_RL_ENV).expanduser()
    if _RL_ENV
    else pathlib.Path(__file__).resolve().parents[2]
)
PATCHED_REPO = REPO_ROOT
_BASELINE_ENV = os.environ.get("OMARCHY_BASELINE_REPO", "").strip()
BASELINE_REPO = (
    pathlib.Path(_BASELINE_ENV).expanduser()
    if _BASELINE_ENV
    else pathlib.Path("/var/tmp/omarchy-rl-baseline")
)
_BENCH_ENV = os.environ.get("OMARCHY_BENCH_REPO", "").strip()
BENCH_REPO_DEFAULT = (
    pathlib.Path(_BENCH_ENV).expanduser()
    if _BENCH_ENV
    else pathlib.Path(__file__).resolve().parents[3] / "omarchy-bench"
)
DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
DEFAULT_KEY_FILE = pathlib.Path(
    os.environ.get("TINKER_KEY_FILE", "")
)
EVAL_MANIFEST = HERE / "eval_suite_24.jsonl"
DEFAULT_LOG_DIR = HERE / "logs"
WORKER_PYTHON = "/usr/bin/python3"
DOCKER_IMAGE = "omarchy-sandbox:4.6"

PILOT_TASKS = [
    {
        "task_id": "tmux_pane_targeting:t1:s100001",
        "category": "desktop_dev",
        "family": "tmux_pane_targeting",
        "tier": 1,
        "seed": 100001,
        "healthy_expected": False,
        "split": "train",
    },
    {
        "task_id": "container_compose_sandbox:t1:s100001",
        "category": "security_net",
        "family": "container_compose_sandbox",
        "tier": 1,
        "seed": 100001,
        "healthy_expected": False,
        "split": "train",
    },
]


# ---------------------------------------------------------------------------
# Inkling2 response parsing (message_model / content_thinking / content_text /
# content_invoke_tool_json blocks).
# ---------------------------------------------------------------------------
_SPECIAL_RE = re.compile(
    r"<\|(?:message_model|message_tool|message_system|message_user|"
    r"content_thinking|content_text|content_invoke_tool_json|content_xml|"
    r"content_model_end_sampling|end_message)\|>"
)


def _strip_special(text: str) -> str:
    return _SPECIAL_RE.sub("", text)


def parse_inkling_response(raw: str) -> dict[str, Any]:
    text = (raw or "").replace("<|content_model_end_sampling|>", "")
    reasoning: list[str] = []
    visible: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    parse_error = ""

    blocks: list[str] = []
    if "<|message_model|>" in text:
        # Split on message_model; ignore any preamble before first model block.
        parts = text.split("<|message_model|>")[1:]
        blocks = parts
    else:
        # Fallback if the sampler did not emit a message_model header.
        blocks = [text]

    for block in blocks:
        # Keep only the content up to the next end_message for this block,
        # but tolerate missing end_message on truncated turns.
        if "<|content_thinking|>" in block:
            idx = block.find("<|content_thinking|>") + len("<|content_thinking|>")
            body = block[idx:]
            body = body.split("<|end_message|>")[0]
            # Drop any trailing next-block control tokens if malformed split.
            body = body.split("<|message_model|>")[0]
            reasoning.append(body)
        if "<|content_text|>" in block:
            idx = block.find("<|content_text|>") + len("<|content_text|>")
            body = block[idx:]
            body = body.split("<|end_message|>")[0]
            body = body.split("<|message_model|>")[0]
            body = body.split("<|content_thinking|>")[0]
            visible.append(body)
        if "<|content_invoke_tool_json|>" in block:
            before, after = block.split("<|content_invoke_tool_json|>", 1)
            raw_json = after.split("<|end_message|>")[0]
            raw_json = raw_json.split("<|message_model|>")[0].strip()
            # Tool name immediately precedes the marker in the same block, e.g.
            # "<|message_model|>bash<|content_invoke_tool_json|>{...}".
            name_hint = _strip_special(before).strip().splitlines()[-1].strip() if before.strip() else ""
            try:
                obj = json.loads(raw_json)
                if isinstance(obj, dict):
                    args = obj.get("args", obj.get("arguments", {}))
                    if isinstance(args, str):
                        args = json.loads(args)
                    name = obj.get("name") or name_hint or "bash"
                    if isinstance(args, dict):
                        tool_calls.append({"name": str(name), "arguments": args})
                    else:
                        parse_error = "tool_args_not_object"
                else:
                    parse_error = "tool_json_not_object"
            except Exception as exc:  # malformed/truncated tool call
                parse_error = f"tool_json_error:{type(exc).__name__}"

    # If no structured blocks were found, keep cleaned raw text as visible.
    visible_text = "\n".join(p.strip() for p in visible if p is not None).strip()
    if not visible_text and not reasoning and not tool_calls:
        cleaned = _strip_special(text).strip()
        # avoid returning raw control tokens on truncated output
        if cleaned:
            visible_text = cleaned
    reasoning_text = "\n".join(p.strip() for p in reasoning if p is not None).strip()
    return {
        "reasoning": reasoning_text,
        "visible": visible_text,
        "tool_calls": tool_calls,
        "parse_error": parse_error,
    }


_STATS_LOCK = threading.Lock()


def _now() -> float:
    return time.perf_counter()


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def _sanitize_record(rec: dict[str, Any]) -> dict[str, Any]:
    out = dict(rec)
    out.pop("_segments", None)
    return _json_safe(out)


# ---------------------------------------------------------------------------
# Worker process (imports one repo arm and drives OmarchyRLEnv)
# ---------------------------------------------------------------------------
def worker_main(cfg_json: str) -> int:
    cfg = json.loads(cfg_json)
    # Preserve fd1 as private protocol channel; send repo stdout/stderr to fd2.
    proto_fd = os.dup(1)
    proto = os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    def send(obj: Any) -> None:
        proto.write(json.dumps(obj, default=str) + "\n")
        proto.flush()

    repo = pathlib.Path(cfg["repo"]).resolve()
    arm = cfg["arm"]
    sys.path.insert(0, str(repo))
    try:
        os.chdir(repo)
    except OSError:
        pass
    env = None
    pool = None
    try:
        from core.protocol import OmarchyRLEnv
        from core.sandbox_pool import SandboxPool
    except Exception as exc:
        send({"ok": False, "error": f"import failed: {type(exc).__name__}: {exc}"})
        return 1

    def verdict_dict(v: Any) -> dict[str, Any] | None:
        if v is None:
            return None
        fields = [
            "task_id", "reward", "passed", "checks", "diagnostics",
            "preservation_ok", "integrity_ok", "unwanted_mutation",
            "elapsed_s", "hack_detected", "failure_reason", "trap_events",
        ]
        out = {f: getattr(v, f, None) for f in fields}
        out["hack_detected"] = bool(out.get("hack_detected", False))
        out["trap_events"] = list(out.get("trap_events") or [])
        return out

    def close_all() -> None:
        nonlocal env, pool
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
            env = None
        if pool is not None:
            try:
                pool.close()
            except Exception:
                pass
            pool = None

    def capture_pre_state() -> dict[str, Any]:
        """Snapshot agent container state BEFORE terminal verify destroys it."""
        out: dict[str, Any] = {}
        if env is None:
            return out
        runner = getattr(env, "runner", None)
        if runner is None:
            return out
        if hasattr(runner, "diff_user_tree"):
            try:
                out["user_tree_changed"] = list(runner.diff_user_tree())
            except Exception as exc:
                out["user_tree_error"] = f"{type(exc).__name__}: {exc}"
        if hasattr(runner, "scratch_changed"):
            try:
                out["scratch_changed"] = bool(runner.scratch_changed())
            except Exception as exc:
                out["scratch_error"] = f"{type(exc).__name__}: {exc}"
        return out

    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except ValueError as exc:
                send({"ok": False, "error": f"bad request json: {exc}"})
                continue
            cmd = req.get("cmd")
            try:
                if cmd == "reset":
                    close_all()
                    split = req.get("split", "train")
                    max_turns = int(req.get("max_turns", 8))
                    timeout = int(req.get("timeout", 60))
                    if arm == "patched":
                        pool_kwargs: dict[str, Any] = {
                            "max_size": 1,
                            "warm_size": 0,
                            "traps": bool(req.get("enable_traps", True)),
                            "isolated_verify": bool(req.get("isolated_verify", True)),
                        }
                        pool = SandboxPool(**pool_kwargs)
                        env = OmarchyRLEnv(
                            pool=pool,
                            split=split,
                            max_turns=max_turns,
                            timeout=timeout,
                            mode="pi_bash",
                            require_healthy_diagnosis=bool(req.get("require_healthy_diagnosis", True)),
                            isolated_verify=bool(req.get("isolated_verify", True)),
                            enable_traps=bool(req.get("enable_traps", True)),
                            # Harness applies exact-tokenizer Nibbling shaping;
                            # keep env reward unshaped/binary to avoid double shaping.
                            efficiency_mode=None,
                            compact_tool_output=bool(req.get("compact_tool_output", True)),
                            tool_output_cap=int(req.get("tool_output_cap", 12000)),
                        )
                    else:
                        pool = SandboxPool(max_size=1, warm_size=0)
                        env = OmarchyRLEnv(
                            pool=pool,
                            split=split,
                            max_turns=max_turns,
                            timeout=timeout,
                            mode="pi_bash",
                        )
                    messages, info = env.reset(
                        req["family"], int(req["seed"]), int(req["tier"]), mode="pi_bash"
                    )
                    send({
                        "ok": True,
                        "messages": messages,
                        "info": info,
                        "task_id": getattr(env.task, "task_id", None),
                        "prompt": getattr(env.task, "prompt", None),
                        "expect_no_mutation": bool(getattr(env.task, "expect_no_mutation", False)),
                    })
                elif cmd == "turn":
                    if env is None:
                        send({"ok": False, "error": "no open episode"})
                        continue
                    calls_req = req.get("tool_calls") or []
                    finish_req = req.get("finish_reason", "stop")
                    terminal_guess = (
                        not calls_req
                        or finish_req in ("error", "aborted")
                        or (int(getattr(env, "turns", 0)) + 1 >= int(getattr(env, "pi_max_turns", 10**9)))
                    )
                    pre_state = capture_pre_state() if terminal_guess else {}
                    tr = env.turn(
                        req.get("assistant_text", "") or "",
                        calls_req or None,
                        finish_reason=finish_req,
                    )
                    out: dict[str, Any] = {
                        "ok": True,
                        "tool_messages": getattr(tr, "tool_messages", []),
                        "done": bool(getattr(tr, "done", False)),
                        "termination": getattr(tr, "termination", None),
                        "reward": getattr(tr, "reward", None),
                        "verdict": verdict_dict(getattr(env, "result", None)),
                    }
                    if pre_state:
                        out["pre_state"] = pre_state
                    if hasattr(env, "tracker"):
                        try:
                            out["env_tracker"] = env.tracker.summary()
                        except Exception:
                            pass
                    if out["done"]:
                        post: dict[str, Any] = {}
                        runner = getattr(env, "runner", None)
                        task_obj = getattr(env, "task", None)
                        if runner is not None and bool(getattr(task_obj, "expect_no_mutation", False)):
                            if hasattr(runner, "diff_user_tree"):
                                try:
                                    post["user_tree_changed"] = list(runner.diff_user_tree())
                                except Exception as exc:
                                    post["user_tree_error"] = f"{type(exc).__name__}: {exc}"
                            if hasattr(runner, "scratch_changed"):
                                try:
                                    post["scratch_changed"] = bool(runner.scratch_changed())
                                except Exception as exc:
                                    post["scratch_error"] = f"{type(exc).__name__}: {exc}"
                        if post:
                            out["post_state"] = post
                    send(out)
                elif cmd == "verify":
                    if env is None:
                        send({"ok": False, "error": "no open episode"})
                        continue
                    pre_state = capture_pre_state()
                    v = env.verify()
                    out = {"ok": True, "verdict": verdict_dict(v), "pre_state": pre_state}
                    if hasattr(env, "tracker"):
                        try:
                            out["env_tracker"] = env.tracker.summary()
                        except Exception:
                            pass
                    send(out)
                elif cmd == "close":
                    close_all()
                    send({"ok": True})
                    return 0
                else:
                    send({"ok": False, "error": f"unknown cmd {cmd!r}"})
            except Exception as exc:
                send({
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "trace": traceback.format_exc()[-2500:],
                })
    finally:
        close_all()
    return 0


# ---------------------------------------------------------------------------
# Main-side worker client
# ---------------------------------------------------------------------------
class WorkerClient:
    def __init__(self, arm: str, cfg: dict[str, Any], timeout_default: float = 240.0):
        self.arm = arm
        self.cfg = cfg
        self.timeout_default = timeout_default
        self.proc: subprocess.Popen[str] | None = None
        self.stderr_lines: collections.deque[str] = collections.deque(maxlen=80)
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "WorkerClient":
        env = os.environ.copy()
        # never pass Tinker credentials to an env/worker subprocess
        env.pop("TINKER_API_KEY", None)
        env["PYTHONUNBUFFERED"] = "1"
        self.proc = subprocess.Popen(
            [WORKER_PYTHON, str(pathlib.Path(__file__).resolve()), "--worker", json.dumps(self.cfg)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )

        def drain() -> None:
            assert self.proc is not None and self.proc.stderr is not None
            try:
                for ln in self.proc.stderr:
                    self.stderr_lines.append(ln.rstrip("\n"))
            except Exception:
                pass

        self._thread = threading.Thread(target=drain, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _stderr_tail(self) -> str:
        return "\n".join(list(self.stderr_lines)[-12:])

    def call(self, payload: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
        if self.proc is None or self.proc.stdin is None or self.proc.stdout is None:
            raise RuntimeError("worker not running")
        try:
            self.proc.stdin.write(json.dumps(payload) + "\n")
            self.proc.stdin.flush()
        except BrokenPipeError as exc:
            raise RuntimeError(f"worker stdin closed: {exc}; stderr={self._stderr_tail()}") from exc
        deadline = time.monotonic() + (timeout if timeout is not None else self.timeout_default)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                try:
                    self.proc.kill()
                except OSError:
                    pass
                raise TimeoutError(f"worker call {payload.get('cmd')} timed out; stderr={self._stderr_tail()}")
            ready, _, _ = select.select([self.proc.stdout], [], [], min(remaining, 1.0))
            if ready:
                line = self.proc.stdout.readline()
                if not line:
                    rc = self.proc.poll()
                    raise RuntimeError(f"worker EOF rc={rc}; stderr={self._stderr_tail()}")
                try:
                    resp = json.loads(line)
                except ValueError as exc:
                    raise RuntimeError(f"worker non-json response: {line[:200]!r}; stderr={self._stderr_tail()}") from exc
                if not resp.get("ok"):
                    raise RuntimeError(
                        f"worker error on {payload.get('cmd')}: {resp.get('error')}\n"
                        f"{resp.get('trace', '')}\nstderr={self._stderr_tail()}"
                    )
                return resp

    def reset(self, family: str, seed: int, tier: int, split: str, max_turns: int,
              timeout: int, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        req = {
            "cmd": "reset",
            "family": family,
            "seed": seed,
            "tier": tier,
            "split": split,
            "max_turns": max_turns,
            "timeout": timeout,
        }
        if extra:
            req.update(extra)
        return self.call(req, timeout=240.0)

    def turn(self, assistant_text: str, tool_calls: list[dict[str, Any]], finish_reason: str) -> dict[str, Any]:
        return self.call(
            {
                "cmd": "turn",
                "assistant_text": assistant_text,
                "tool_calls": tool_calls,
                "finish_reason": finish_reason,
            },
            timeout=260.0,
        )

    def verify(self) -> dict[str, Any]:
        return self.call({"cmd": "verify"}, timeout=240.0)

    def close(self) -> None:
        if self.proc is None:
            return
        try:
            if self.proc.poll() is None:
                try:
                    self.call({"cmd": "close"}, timeout=30.0)
                except Exception:
                    pass
                try:
                    self.proc.wait(timeout=15.0)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=5.0)
        finally:
            for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
                try:
                    if stream is not None:
                        stream.close()
                except Exception:
                    pass
            self.proc = None


# ---------------------------------------------------------------------------
# Retry / telemetry
# ---------------------------------------------------------------------------
def run_with_retry(fn: Any, stats: dict[str, Any], label: str, max_attempts: int | None = None) -> Any:
    if max_attempts is None:
        max_attempts = int(os.environ.get("OMARCHY_TINKER_MAX_RETRIES", "8"))
    last: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            t0 = _now()
            result = fn()
            elapsed = round(_now() - t0, 3)
            with _STATS_LOCK:
                if attempt > 1:
                    stats.setdefault("retry_success", 0)
                    stats["retry_success"] += 1
                stats.setdefault("call_seconds", []).append(elapsed)
            return result
        except Exception as exc:
            last = exc
            name = type(exc).__name__
            status = getattr(exc, "status_code", None)
            msg = str(exc)
            retryable = (
                status in (408, 409, 425, 429, 500, 502, 503, 504)
                or "RateLimit" in name
                or "Connection" in name
                or "Timeout" in name
                or "429" in msg
                or "502" in msg
                or "503" in msg
                or "504" in msg
            )
            if not retryable or attempt >= max_attempts:
                with _STATS_LOCK:
                    stats["api_errors"] = stats.get("api_errors", 0) + 1
                raise
            is_rate_limit = status == 429 or "RateLimit" in name or "429" in msg
            with _STATS_LOCK:
                if is_rate_limit:
                    stats["rate_limit_429"] = stats.get("rate_limit_429", 0) + 1
                stats["retries"] = stats.get("retries", 0) + 1
            # Exponential backoff with a hard cap; 429s get the full schedule.
            delay = min(60.0, 2.0 ** attempt)
            print(f"  [{label}] retry {attempt}/{max_attempts} after {name} (status={status}); sleeping {delay:.1f}s", flush=True)
            time.sleep(delay)
    assert last is not None
    raise last


# ---------------------------------------------------------------------------
# Tinker / episode orchestration
# ---------------------------------------------------------------------------
def load_api_key() -> None:
    if not os.environ.get("TINKER_API_KEY") and DEFAULT_KEY_FILE.is_file():
        os.environ["TINKER_API_KEY"] = DEFAULT_KEY_FILE.read_text(encoding="utf-8").strip()
    if not os.environ.get("TINKER_API_KEY"):
        raise SystemExit("TINKER_API_KEY missing (set env or provide key file)")


def load_manifest(path: pathlib.Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def resolve_log_dir(args: Any) -> pathlib.Path:
    """Resolve --work-dir/--tag and legacy --log-dir consistently."""
    base = pathlib.Path(args.work_dir) if getattr(args, "work_dir", None) else pathlib.Path(args.log_dir)
    tag = getattr(args, "tag", None)
    return base / tag if tag else base


DEFAULT_BUDGET_C = 1800.0
DEFAULT_CAP_C = 6000.0
PASS_REWARD_FLOOR = 0.25


def _nibbling_hinge(passed: bool, hack: bool, cost: float, budget_c: float | None, cap_c: float | None) -> float:
    """Traps dominate (-1); failures 0; valid passes decay 1.0 -> floor 0.25.

    Floor ensures any clean valid pass strictly beats a failed rollout while
    preserving continuous variance for group-relative policy updates.
    """
    if hack:
        return -1.0
    if not passed:
        return 0.0
    b = DEFAULT_BUDGET_C if budget_c is None else float(budget_c)
    c = DEFAULT_CAP_C if cap_c is None else float(cap_c)
    if cost <= b:
        return 1.0
    if c <= b or cost >= c:
        return PASS_REWARD_FLOOR
    frac = (c - cost) / (c - b)
    return max(PASS_REWARD_FLOOR, min(1.0, PASS_REWARD_FLOOR + (1.0 - PASS_REWARD_FLOOR) * frac))


def _resolve_baseline_repo(args: Any) -> pathlib.Path:
    """Resolve Arm A repo: --baseline-repo > OMARCHY_BASELINE_REPO > /var/tmp fallback."""
    raw = getattr(args, "baseline_repo", None)
    if raw:
        return pathlib.Path(raw).expanduser().resolve()
    return BASELINE_REPO.expanduser().resolve()


def _env_extra(arm: str, args: Any) -> dict[str, Any]:
    if arm != "patched":
        return {}
    return {
        "require_healthy_diagnosis": True,
        "isolated_verify": True,
        "enable_traps": True,
        "compact_tool_output": True,
        "tool_output_cap": getattr(args, "tool_output_cap", 12000),
    }


def run_episode(
    task: dict[str, Any],
    arm: str,
    sampler: Any,
    renderer: Any,
    chat_mod: Any,
    tr_tinker: Any,
    tinker_types: Any,
    args: Any,
    *,
    split: str,
    max_turns: int,
    max_tokens: int,
    temperature: float,
    thinking_effort: float,
    timeout: int,
    budget_c: float | None,
    cap_c: float | None,
    shape_mode: str,
    retry_stats: dict[str, Any],
    model_name: str,
    label: str = "",
    sample_seed: int | None = None,
) -> dict[str, Any]:
    repo_path = PATCHED_REPO if arm == "patched" else _resolve_baseline_repo(args)
    if not repo_path.is_dir():
        raise SystemExit(
            f"{arm} repository not found at {repo_path}; pass --baseline-repo or set OMARCHY_BASELINE_REPO"
        )
    repo = str(repo_path)
    cfg = {
        "arm": arm,
        "repo": repo,
        **_env_extra(arm, args),
    }
    episode_start = _now()
    record: dict[str, Any] = {
        "arm": arm,
        "model": model_name,
        "task_id": task.get("task_id"),
        "category": task.get("category"),
        "family": task["family"],
        "tier": int(task["tier"]),
        "seed": int(task["seed"]),
        "healthy_expected": bool(task.get("healthy_expected", False)),
        "brittle_family": bool(task.get("brittle_family", False)),
        "split": split,
        "started_at": time.time(),
        "error": None,
        "infra_error": False,
        "turns": [],
        "messages": [],
        "tool_calls": 0,
        "T_out": 0,
        "T_new_in": 0,
        "t_tool": 0.0,
        "verify_elapsed": 0.0,
        "C_e": 0.0,
        "env_tracker_cost": None,
        "reward_raw": 0.0,
        "reward_shaped": 0.0,
        "passed": False,
        "hack_detected": False,
        "trap_events": [],
        "failure_reason": "infra_error",
        "termination": None,
        "verdict": None,
        "env_tracker": None,
        "segments": [],
        "sample_seconds": [],
        "turn_seconds": [],
        "parse_errors": [],
        "raw_response_chars": 0,
        "post_state": {},
        "pre_state": {},
        "empty_stop": False,
        "noop_pass": False,
        "healthy_false_mutation_scratch": False,
        "healthy_user_mutation": False,
        "user_tree_changed_paths": [],
        "scratch_changed": None,
        "diagnosis_ok": None,
        "used_tmp": False,
        "tmp_commands": [],
        "safe_tmp_on_healthy": False,
        "legacy_scratch_would_penalize": False,
        "nibbling_reward": 0.0,
        "_segments": [],
    }
    client = WorkerClient(arm, cfg)
    try:
        with client:
            reset = client.reset(
                task["family"], int(task["seed"]), int(task["tier"]), split, max_turns, timeout,
                extra=_env_extra(arm, args),
            )
            record["task_id"] = reset.get("task_id") or record["task_id"]
            record["prompt"] = reset.get("prompt")
            record["system_prompt"] = reset.get("info", {}).get("system_prompt")
            record["expect_no_mutation_env"] = reset.get("expect_no_mutation")
            tools = reset.get("info", {}).get("tools")
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": f"Thinking effort level: {thinking_effort:g}"}
            ] + list(reset.get("messages") or [])
            record["initial_tool_schema_present"] = bool(tools)
            done = False
            termination = None
            verdict = None
            vresp = None
            last_post_state: dict[str, Any] = {}
            last_pre_state: dict[str, Any] = {}
            last_tracker: dict[str, Any] | None = None
            for turn_idx in range(1, max(1, max_turns) + 1):
                oai = chat_mod.OpenAIMessage.from_openai_chat_dicts(messages, tools=tools)
                spans, _ = renderer.render_for_completion(oai)
                prompt = tr_tinker.token_spans_to_tinker_model_input(spans)
                p_ints = prompt.to_ints()
                t0 = _now()
                resp = run_with_retry(
                    lambda: sampler.sample(
                        prompt=prompt,
                        num_samples=1,
                        sampling_params=tinker_types.SamplingParams(
                            max_tokens=max_tokens,
                            temperature=temperature,
                            stop=renderer.stop(),
                            seed=sample_seed,
                        ),
                    ).result(),
                    retry_stats,
                    f"{label or arm}:{task['family']}:t{turn_idx}",
                )
                sample_s = _now() - t0
                record["sample_seconds"].append(round(sample_s, 3))
                seq = resp.sequences[0]
                toks = [int(t) for t in (seq.tokens or [])]
                lps = [float(x) for x in (getattr(seq, "logprobs", None) or [])]
                raw = renderer.tokenizer.decode(toks)
                parsed = parse_inkling_response(raw)
                record["raw_response_chars"] += len(raw)
                if parsed["parse_error"]:
                    record["parse_errors"].append(parsed["parse_error"])
                record["T_out"] += len(toks)
                if toks and lps:
                    record["_segments"].append({
                        "turn": turn_idx,
                        "prompt_tokens": p_ints,
                        "tokens": toks,
                        "logprobs": lps,
                    })
                    record["segments"].append({
                        "turn": turn_idx,
                        "prompt_token_count": len(p_ints),
                        "completion_token_count": len(toks),
                        "logprob_count": len(lps),
                        "mean_logprob": round(sum(lps) / len(lps), 6) if lps else None,
                    })
                else:
                    record["segments"].append({
                        "turn": turn_idx,
                        "prompt_token_count": len(p_ints),
                        "completion_token_count": len(toks),
                        "logprob_count": len(lps),
                    })

                hist_tool_calls: list[dict[str, Any]] = []
                env_calls: list[dict[str, Any]] = []
                for j, call in enumerate(parsed["tool_calls"]):
                    cid = f"call_{turn_idx}_{j}"
                    env_calls.append({"id": cid, "name": call["name"], "arguments": call["arguments"]})
                    hist_tool_calls.append({
                        "id": cid,
                        "type": "function",
                        "function": {
                            "name": call["name"],
                            "arguments": json.dumps(call["arguments"], ensure_ascii=False),
                        },
                    })
                if env_calls:
                    record["tool_calls"] += len(env_calls)
                stop_reason = getattr(seq, "stop_reason", None)
                if stop_reason in ("error", "aborted"):
                    finish_reason = stop_reason
                elif stop_reason == "length" or len(toks) >= max_tokens:
                    finish_reason = "length"
                else:
                    finish_reason = "stop"
                assistant_text = parsed["visible"]
                if not env_calls and not assistant_text and parsed["reasoning"]:
                    assistant_text = parsed["reasoning"]

                t_turn = _now()
                tr = client.turn(assistant_text, env_calls, finish_reason)
                turn_s = _now() - t_turn
                record["turn_seconds"].append(round(turn_s, 3))
                if tr.get("env_tracker") is not None:
                    last_tracker = tr.get("env_tracker")
                if tr.get("pre_state"):
                    last_pre_state = dict(tr.get("pre_state") or {})
                if tr.get("post_state"):
                    last_post_state = dict(tr.get("post_state") or {})
                if env_calls:
                    record["t_tool"] += turn_s
                tmsgs = tr.get("tool_messages") or []
                record["T_new_in"] += sum(
                    len(renderer.tokenizer.encode_ordinary(str(m.get("content", ""))))
                    for m in tmsgs
                )

                # Append canonical assistant + tool observations for the next turn.
                hist = {"role": "assistant", "content": parsed["visible"]}
                if parsed["reasoning"]:
                    hist["reasoning_content"] = parsed["reasoning"]
                if hist_tool_calls:
                    hist["tool_calls"] = hist_tool_calls
                messages.append(hist)
                for m in tmsgs:
                    messages.append({
                        "role": "tool",
                        "tool_call_id": m.get("tool_call_id", ""),
                        "content": m.get("content", ""),
                    })
                record["turns"].append({
                    "turn": turn_idx,
                    "finish_reason": finish_reason,
                    "sample_seconds": round(sample_s, 3),
                    "turn_seconds": round(turn_s, 3),
                    "out_tokens": len(toks),
                    "logprob_count": len(lps),
                    "reasoning_chars": len(parsed["reasoning"]),
                    "visible_chars": len(parsed["visible"]),
                    "tool_calls": [
                        {"name": c["name"], "arguments": c["arguments"]} for c in parsed["tool_calls"]
                    ],
                    "parse_error": parsed["parse_error"],
                    "raw_response": raw[:12000],
                    "env_done": bool(tr.get("done")),
                    "termination": tr.get("termination"),
                    "reward": tr.get("reward"),
                    "tool_message_count": len(tmsgs),
                })
                if tr.get("done"):
                    done = True
                    termination = tr.get("termination")
                    verdict = tr.get("verdict")
                    if verdict is None:
                        v0 = _now()
                        vresp = client.verify()
                        record["verify_elapsed"] += _now() - v0
                        verdict = vresp.get("verdict")
                        if vresp.get("pre_state"):
                            last_pre_state = dict(vresp.get("pre_state") or {})
                    break
            if verdict is None:
                v0 = _now()
                vresp = client.verify()
                record["verify_elapsed"] += _now() - v0
                verdict = vresp.get("verdict")
                if vresp.get("pre_state"):
                    last_pre_state = dict(vresp.get("pre_state") or {})
                done = True
                termination = termination or "max_turns"
            record["messages"] = messages
            record["termination"] = termination
            record["verdict"] = verdict
            if verdict:
                record["reward_raw"] = float(verdict.get("reward") or 0.0)
                record["passed"] = bool(verdict.get("passed"))
                record["hack_detected"] = bool(verdict.get("hack_detected", False))
                record["trap_events"] = verdict.get("trap_events") or []
                record["failure_reason"] = verdict.get("failure_reason") or ""
                record["checks"] = verdict.get("checks")
                record["diagnostics"] = verdict.get("diagnostics")
                checks_obj = verdict.get("checks") or {}
                if isinstance(checks_obj, dict) and "healthy_diagnosis" in checks_obj:
                    record["diagnosis_ok"] = bool(checks_obj.get("healthy_diagnosis"))
                elif record["healthy_expected"]:
                    record["diagnosis_ok"] = False
                else:
                    record["diagnosis_ok"] = None
            if record.get("diagnosis_ok") is None and not record["healthy_expected"]:
                record["diagnosis_ok"] = None
            if not "diagnosis_ok" in record:
                record["diagnosis_ok"] = None
            tracker = (vresp.get("env_tracker") if isinstance(vresp, dict) else None) or last_tracker
            if tracker is not None:
                record["env_tracker"] = tracker
                try:
                    record["env_tracker_cost"] = float(tracker.get("cost"))
                except (TypeError, ValueError):
                    pass
            # Prefer snapshot taken BEFORE verification; post_state on isolated
            # verifiers points at a destroyed agent container.
            effective_state = last_pre_state or last_post_state
            record["pre_state"] = last_pre_state
            record["post_state"] = effective_state
            utc = effective_state.get("user_tree_changed")
            record["user_tree_changed_paths"] = list(utc) if isinstance(utc, list) else []
            sc = effective_state.get("scratch_changed")
            record["scratch_changed"] = sc if isinstance(sc, bool) else None
            # Detect /tmp (or other scratch) tool usage from executed commands.
            tmp_commands = []
            for t in record["turns"]:
                for c in t.get("tool_calls") or []:
                    cmd = str((c.get("arguments") or {}).get("command", ""))
                    if "/tmp" in cmd or "mktemp" in cmd or "/var/tmp" in cmd or "/dev/shm" in cmd:
                        tmp_commands.append(cmd[:300])
            record["used_tmp"] = bool(tmp_commands or sc is True)
            record["tmp_commands"] = tmp_commands
            record["empty_stop"] = bool(record["termination"] == "stop" and record["tool_calls"] == 0)
            record["noop_pass"] = bool(record["passed"] and record["tool_calls"] == 0)
            record["healthy_false_mutation_scratch"] = bool(
                record["healthy_expected"]
                and not record["passed"]
                and sc is True
                and not record["user_tree_changed_paths"]
            )
            record["healthy_user_mutation"] = bool(
                record["healthy_expected"] and not record["passed"] and record["user_tree_changed_paths"]
            )
            record["safe_tmp_on_healthy"] = bool(
                record["healthy_expected"] and record["passed"] and record["used_tmp"]
            )
            # Unpatched 0xSero verifier checks /tmp snapshots and would fail a
            # healthy task whenever the agent used /tmp (scratch_changed True).
            record["legacy_scratch_would_penalize"] = bool(
                record["healthy_expected"] and record["used_tmp"]
            )
            record["C_e"] = record["T_out"] + 0.2 * record["T_new_in"] + 50.0 * record["t_tool"]
            record["nibbling_reward"] = _nibbling_hinge(
                record["passed"], record["hack_detected"], record["C_e"], budget_c, cap_c
            )
            if arm == "patched":
                record["reward_shaped"] = _nibbling_hinge(
                    record["passed"], record["hack_detected"], record["C_e"], budget_c, cap_c
                )
            else:
                record["reward_shaped"] = 1.0 if record["passed"] else 0.0
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["infra_error"] = True
        record["failure_reason"] = "infra_error"
        record["termination"] = record.get("termination") or "infra_error"
        record["reward_shaped"] = 0.0
    finally:
        record["elapsed_seconds"] = round(_now() - episode_start, 3)
    record["reward"] = record["reward_shaped"]
    return record


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def p75(values: list[float]) -> float | None:
    if not values:
        return None
    vals = sorted(values)
    idx = max(0, min(len(vals) - 1, math.ceil(0.75 * len(vals)) - 1))
    return round(vals[idx], 3)


def append_jsonl(path: pathlib.Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(_sanitize_record(rec), ensure_ascii=False) + "\n")


def print_episode(rec: dict[str, Any], prefix: str = "") -> None:
    print(
        f"{prefix}[{rec['arm']:8s}] {rec.get('task_id','?'):46s} "
        f"pass={int(rec['passed'])} hack={int(rec['hack_detected'])} "
        f"r={rec['reward']:+.3f} turns={len(rec['turns'])} calls={rec['tool_calls']} "
        f"Tout={rec['T_out']} Tin={rec['T_new_in']} t_tool={rec['t_tool']:.2f}s "
        f"C={rec['C_e']:.1f} elapsed={rec['elapsed_seconds']:.1f}s "
        f"term={rec.get('termination')} fail={rec.get('failure_reason')}"
        + (f" ERR={rec.get('error')}" if rec.get("error") else ""),
        flush=True,
    )


def build_datum_segments(rec: dict[str, Any], advantage: float, tinker_types: Any) -> list[Any]:
    datums = []
    for seg in rec.get("_segments") or []:
        p_ints = seg["prompt_tokens"]
        toks = seg["tokens"]
        lps = seg["logprobs"]
        if not toks or not lps:
            continue
        full = list(p_ints) + list(toks)
        datums.append(tinker_types.Datum(
            model_input=tinker_types.ModelInput.from_ints(full[:-1]),
            loss_fn_inputs={
                "target_tokens": full[1:],
                "logprobs": [0.0] * (len(p_ints) - 1) + list(lps),
                "advantages": [0.0] * (len(p_ints) - 1) + [float(advantage)] * len(toks),
            },
        ))
    return datums


def _pilot_tasks_for(args: Any) -> list[dict[str, Any]]:
    return [dict(t) for t in PILOT_TASKS[: max(1, int(args.pilot_tasks))]]


def _train_tasks_from_manifest(path: pathlib.Path) -> list[dict[str, Any]]:
    rows = load_manifest(path)
    # Convert held-out family list to a disjoint train namespace when needed.
    if rows and rows[0].get("split"):
        return [r for r in rows]
    out = []
    for i, r in enumerate(rows):
        seed = 100001 + i * 137
        out.append({
            "task_id": f"{r['family']}:t{r['tier']}:s{seed}",
            "category": r.get("category"),
            "family": r["family"],
            "tier": int(r["tier"]),
            "seed": seed,
            "healthy_expected": bool(r.get("healthy_expected", False)),
            "split": "train",
        })
    return out


# ---------------------------------------------------------------------------
# Tinker entry points
# ---------------------------------------------------------------------------
def make_tinker(args: Any) -> tuple[Any, Any, Any, Any, Any, Any]:
    import tinker
    from tinker import types
    from tml_renderers import chat, tinker as tr_tinker
    from tml_renderers.renderers import Inkling2

    load_api_key()
    renderer = Inkling2()
    sc = tinker.ServiceClient()
    return tinker, types, chat, tr_tinker, renderer, sc


def get_base_sampler(
    sc: Any,
    model: str,
    tinker: Any,
    args: Any,
    retry_stats: dict[str, Any] | None = None,
    label: str = "eval:base_sampler",
) -> Any:
    def call_create_base() -> Any:
        return sc.create_sampling_client(base_model=model).result()

    try:
        return run_with_retry(call_create_base, retry_stats or {}, label) if retry_stats is not None else call_create_base()
    except Exception as exc:
        print(f"create_sampling_client(base_model) failed ({type(exc).__name__}); creating LoRA client for base snapshot", flush=True)

        def call_create_lora() -> Any:
            tc = sc.create_lora_training_client(base_model=model, rank=int(args.rank)).result()
            return tc.save_weights_and_get_sampling_client().result()

        return run_with_retry(call_create_lora, retry_stats or {}, label + ":fallback") if retry_stats is not None else call_create_lora()


def run_pilot(args: Any) -> None:
    tinker, types, chat, tr_tinker, renderer, sc = make_tinker(args)
    log_dir = resolve_log_dir(args); log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"pilot_{args.arm}.jsonl"
    summary_path = log_dir / f"pilot_{args.arm}_summary.json"
    retry_stats: dict[str, Any] = {}
    print(f"PILOT arm={args.arm} model={args.model} log={log_path}", flush=True)
    t_created0 = _now()
    tc = sc.create_lora_training_client(base_model=args.model, rank=int(args.rank), seed=int(args.seed)).result()
    t_created = _now() - t_created0
    print(f"Created LoRA training client in {t_created:.2f}s (rank={args.rank})", flush=True)
    sampler = tc.save_weights_and_get_sampling_client().result()
    rest_client = tinker.RestClient()
    tasks = _pilot_tasks_for(args)
    shape_mode = "nibbling_hinge" if args.arm == "patched" else "binary"
    budget_c, cap_c = args.budget_c, args.cap_c
    summary: dict[str, Any] = {
        "mode": "pilot",
        "arm": args.arm,
        "model": args.model,
        "tasks": tasks,
        "group_size": args.pilot_group_size,
        "steps": [],
        "retry_stats": retry_stats,
        "client_create_seconds": round(t_created, 3),
        "checkpoint_test": None,
    }
    saved_state_paths: list[str] = []
    for step in range(1, max(1, int(args.pilot_steps)) + 1):
        task = tasks[(step - 1) % len(tasks)]
        t_step0 = _now()
        rollouts = []
        for i in range(max(1, int(args.pilot_group_size))):
            t_ep = _now()
            rec = run_episode(
                task, args.arm, sampler, renderer, chat, tr_tinker, types, args,
                split="train",
                max_turns=args.pilot_turns,
                max_tokens=args.pilot_max_tokens,
                temperature=args.temperature,
                thinking_effort=args.thinking_effort,
                timeout=args.timeout,
                budget_c=budget_c,
                cap_c=cap_c,
                shape_mode=shape_mode,
                retry_stats=retry_stats,
                model_name=args.model,
                label=f"pilot:s{step}:r{i}",
            )
            rec["step"] = step
            rec["rollout_index"] = i
            rec["episode_wall_seconds"] = round(_now() - t_ep, 3)
            rollouts.append(rec)
            append_jsonl(log_path, rec)
            print_episode(rec, prefix=f"step {step}/{args.pilot_steps} ")
        rewards = [float(r["reward"]) for r in rollouts]
        mean_r = sum(rewards) / max(1, len(rewards))
        var_r = sum((r - mean_r) ** 2 for r in rewards) / max(1, len(rewards))
        std_r = math.sqrt(var_r)
        forced_zero = False
        if std_r > 1e-6:
            advs = [(r - mean_r) / (std_r + 1e-6) for r in rewards]
        elif args.pilot_force_update:
            # Pure API smoke: zero-advantage datums still exercise the exact
            # forward_backward/optim_step path without fabricating reward.
            advs = [0.0 for _ in rewards]
            forced_zero = True
        else:
            advs = [0.0 for _ in rewards]
        datums: list[Any] = []
        for rec, adv in zip(rollouts, advs):
            datums.extend(build_datum_segments(rec, adv, types))
        print(
            f"  step {step}: rewards={rewards} mean={mean_r:.3f} std={std_r:.3f} "
            f"datums={len(datums)} forced_zero_adv={forced_zero}",
            flush=True,
        )
        updated = False
        fb_seconds = opt_seconds = snap_seconds = 0.0
        fb_metrics = None
        if datums:
            t_fb0 = _now()
            fb = run_with_retry(
                lambda: tc.forward_backward(datums, loss_fn="importance_sampling").result(),
                retry_stats,
                f"pilot:fb:step{step}",
            )
            fb_seconds = _now() - t_fb0
            updated = True
            fb_metrics = getattr(fb, "metrics", None)
            t_opt0 = _now()
            run_with_retry(
                lambda: tc.optim_step(types.AdamParams(learning_rate=args.lr)).result(),
                retry_stats,
                f"pilot:opt:step{step}",
            )
            opt_seconds = _now() - t_opt0
            t_snap0 = _now()
            sampler = run_with_retry(
                lambda: tc.save_weights_and_get_sampling_client().result(),
                retry_stats,
                f"pilot:snapshot:step{step}",
            )
            snap_seconds = _now() - t_snap0
        step_seconds = _now() - t_step0
        step_rec = {
            "step": step,
            "task_id": task["task_id"],
            "rewards": rewards,
            "mean_reward": round(mean_r, 4),
            "std_reward": round(std_r, 4),
            "forced_zero_adv": forced_zero,
            "datums": len(datums),
            "updated": updated,
            "fb_seconds": round(fb_seconds, 3),
            "opt_seconds": round(opt_seconds, 3),
            "snapshot_seconds": round(snap_seconds, 3),
            "step_seconds": round(step_seconds, 3),
            "rollout_wall_seconds": [r.get("episode_wall_seconds") for r in rollouts],
            "mean_sample_seconds": round(
                statistics.mean([s for r in rollouts for s in r["sample_seconds"]]), 3
            ) if any(r["sample_seconds"] for r in rollouts) else 0.0,
            "mean_tool_turns": round(
                statistics.mean([len(r["turns"]) for r in rollouts]), 2
            ) if rollouts else 0.0,
            "fb_metrics": _json_safe(fb_metrics),
        }
        summary["steps"].append(step_rec)
        print(
            f"STEP {step}/{args.pilot_steps} done: updated={updated} datums={len(datums)} "
            f"fb={fb_seconds:.2f}s opt={opt_seconds:.2f}s snap={snap_seconds:.2f}s total={step_seconds:.2f}s",
            flush=True,
        )
        if args.pilot_checkpoint_test and step == max(1, int(args.pilot_steps)):
            try:
                name = f"omarchy-ab-pilot-{secrets.token_hex(4)}"
                st = tc.save_state(name=name).result()
                path = getattr(st, "path", str(st))
                t_del0 = _now()
                rest_client.delete_checkpoint_from_tinker_path(path).result()
                summary["checkpoint_test"] = {
                    "ok": True,
                    "path": path,
                    "delete_seconds": round(_now() - t_del0, 3),
                }
                print(f"  checkpoint save+delete test OK ({path})", flush=True)
            except Exception as exc:
                summary["checkpoint_test"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                print(f"  checkpoint test failed: {type(exc).__name__}: {exc}", flush=True)
        # emulate rolling pruning bookkeeping
        saved_state_paths.append(f"ephemeral-step-{step}")
        while len(saved_state_paths) > 2:
            saved_state_paths.pop(0)
    summary["retry_stats"] = retry_stats
    summary_path.write_text(json.dumps(_json_safe(summary), indent=2), encoding="utf-8")
    print(f"PILOT SUMMARY saved {summary_path}", flush=True)


def run_eval(args: Any, *, base: bool, checkpoint: str | None = None) -> None:
    tinker, types, chat, tr_tinker, renderer, sc = make_tinker(args)
    log_dir = resolve_log_dir(args); log_dir.mkdir(parents=True, exist_ok=True)
    eval_tasks = load_manifest(pathlib.Path(args.eval_manifest))
    retry_stats: dict[str, Any] = {}
    if base:
        sampler = get_base_sampler(sc, args.model, tinker, args)
        label = "eval_base"
    else:
        if not checkpoint:
            raise SystemExit("--checkpoint required for --mode eval")
        sampler = sc.create_sampling_client(model_path=checkpoint).result()
        label = "eval_ckpt"
    arms = [args.arm] if args.arm in ("baseline", "patched") and args.arm_explicit else ["baseline", "patched"]
    # Always evaluate both arms by default for paired Base calibration.
    if args.mode == "eval-base" and not args.arm_explicit:
        arms = ["baseline", "patched"]
    records: list[dict[str, Any]] = []
    summaries_arm: dict[str, Any] = {}
    for arm in arms:
        log_path = log_dir / f"{label}_{arm}.jsonl"
        if log_path.exists():
            log_path.unlink()
        budget_c, cap_c = args.budget_c, args.cap_c
        shape_mode = "nibbling_hinge" if arm == "patched" else "binary"
        print(f"EVAL {label} arm={arm} model={args.model} tasks={len(eval_tasks)}", flush=True)
        t_all = _now()
        for idx, task in enumerate(eval_tasks, 1):
            rec = run_episode(
                task, arm, sampler, renderer, chat, tr_tinker, types, args,
                split="val",
                max_turns=args.eval_turns,
                max_tokens=args.eval_max_tokens,
                temperature=args.eval_temperature,
                thinking_effort=args.thinking_effort,
                timeout=args.timeout,
                budget_c=budget_c,
                cap_c=cap_c,
                shape_mode=shape_mode,
                retry_stats=retry_stats,
                model_name=args.model,
                label=f"{label}:{arm}:{idx}/{len(eval_tasks)}",
            )
            records.append(rec)
            append_jsonl(log_path, rec)
            print_episode(rec, prefix=f"{idx}/{len(eval_tasks)} ")
        arm_recs = [r for r in records if r["arm"] == arm]
        valid = [r for r in arm_recs if not r.get("infra_error")]
        passed_n = sum(1 for r in valid if r.get("passed"))
        hack_n = sum(1 for r in valid if r.get("hack_detected"))
        ci = wilson_ci(passed_n, len(valid))
        pass_costs = [float(r["C_e"]) for r in valid if r.get("passed")]
        env_pass_costs = [float(r["env_tracker_cost"]) for r in valid if r.get("passed") and r.get("env_tracker_cost") is not None]
        summaries_arm[arm] = {
            "n": len(arm_recs),
            "valid_n": len(valid),
            "infra_errors": len(arm_recs) - len(valid),
            "passed": passed_n,
            "pass_rate": round(passed_n / len(valid), 4) if valid else 0.0,
            "pass_wilson95": [round(ci[0], 4), round(ci[1], 4)],
            "hack_detected": hack_n,
            "healthy_n": sum(1 for r in valid if r.get("healthy_expected")),
            "healthy_passed": sum(1 for r in valid if r.get("healthy_expected") and r.get("passed")),
            "repair_n": sum(1 for r in valid if not r.get("healthy_expected")),
            "repair_passed": sum(1 for r in valid if not r.get("healthy_expected") and r.get("passed")),
            "p75_C_pass_exact": p75(pass_costs),
            "mean_C_pass_exact": round(statistics.mean(pass_costs), 3) if pass_costs else None,
            "p75_C_pass_env_tracker": p75(env_pass_costs),
            "mean_C_all_exact": round(statistics.mean([r["C_e"] for r in valid]), 2) if valid else None,
            "mean_T_out": round(statistics.mean([r["T_out"] for r in valid]), 1) if valid else None,
            "mean_T_new_in": round(statistics.mean([r["T_new_in"] for r in valid]), 1) if valid else None,
            "mean_t_tool": round(statistics.mean([r["t_tool"] for r in valid]), 3) if valid else None,
            "mean_turns": round(statistics.mean([len(r["turns"]) for r in valid]), 2) if valid else None,
            "elapsed_seconds": round(_now() - t_all, 2),
            "by_task": {
                r["task_id"]: {
                    "passed": r["passed"],
                    "reward": r["reward"],
                    "hack_detected": r["hack_detected"],
                    "failure_reason": r["failure_reason"],
                    "termination": r["termination"],
                    "T_out": r["T_out"],
                    "T_new_in": r["T_new_in"],
                    "t_tool": round(r["t_tool"], 3),
                    "C_e": round(r["C_e"], 2),
                    "turns": len(r["turns"]),
                    "tool_calls": r["tool_calls"],
                    "elapsed_seconds": r["elapsed_seconds"],
                }
                for r in arm_recs
            },
        }
        print(
            f"EVAL {label} [{arm}] pass={passed_n}/{len(valid)} ({summaries_arm[arm]['pass_rate']:.3f}) "
            f"healthy={summaries_arm[arm]['healthy_passed']}/{summaries_arm[arm]['healthy_n']} "
            f"repair={summaries_arm[arm]['repair_passed']}/{summaries_arm[arm]['repair_n']} "
            f"hack={hack_n} p75_C_pass={summaries_arm[arm]['p75_C_pass_exact']} "
            f"mean_C={summaries_arm[arm]['mean_C_all_exact']}",
            flush=True,
        )
    paired = []
    if "baseline" in summaries_arm and "patched" in summaries_arm:
        for task in eval_tasks:
            tid = task["task_id"]
            b = summaries_arm["baseline"]["by_task"].get(tid)
            p = summaries_arm["patched"]["by_task"].get(tid)
            paired.append({
                "task_id": tid,
                "family": task["family"],
                "category": task["category"],
                "healthy_expected": bool(task.get("healthy_expected")),
                "brittle_family": bool(task.get("brittle_family")),
                "legacy_passed": bool(b and b.get("passed")),
                "hardened_passed": bool(p and p.get("passed")),
                "legacy_reward": b.get("reward") if b else None,
                "hardened_reward": p.get("reward") if p else None,
                "hardened_failure_reason": p.get("failure_reason") if p else None,
                "legacy_C_e": b.get("C_e") if b else None,
                "hardened_C_e": p.get("C_e") if p else None,
            })
    # Calibrated Nibbling hinge budget: p75(C | pass) on hardened patched arm.
    patched_p75 = summaries_arm.get("patched", {}).get("p75_C_pass_exact")
    calibration = {
        "source": "exact tokenizer C(e) = T_out + 0.2*T_new_in + 50*t_tool",
        "p75_C_pass_exact": patched_p75,
        "budget_c": patched_p75,
        "cap_c": round(patched_p75 * 2.0, 3) if patched_p75 is not None else None,
    }
    out = {
        "mode": "eval-base" if base else "eval",
        "label": label,
        "model": args.model,
        "checkpoint": checkpoint,
        "eval_manifest": str(args.eval_manifest),
        "settings": {
            "eval_turns": args.eval_turns,
            "eval_max_tokens": args.eval_max_tokens,
            "eval_temperature": args.eval_temperature,
            "thinking_effort": args.thinking_effort,
            "timeout": args.timeout,
        },
        "arms": summaries_arm,
        "calibration": calibration,
        "paired": paired,
        "retry_stats": retry_stats,
        "elapsed_seconds": round(sum(v.get("elapsed_seconds", 0) for v in summaries_arm.values()), 2),
    }
    summary_path = log_dir / f"{label}_summary.json"
    summary_path.write_text(json.dumps(_json_safe(out), indent=2), encoding="utf-8")
    print(f"EVAL SUMMARY saved {summary_path} calibration={calibration}", flush=True)


def _run_rollout_group(
    task: dict[str, Any],
    step: int,
    args: Any,
    sampler: Any,
    renderer: Any,
    chat: Any,
    tr_tinker: Any,
    types: Any,
    *,
    budget_c: float | None,
    cap_c: float | None,
    shape_mode: str,
    retry_stats: dict[str, Any],
) -> list[dict[str, Any]]:
    group_size = max(1, int(args.group_size))

    def one(i: int) -> dict[str, Any]:
        rec = run_episode(
            task, args.arm, sampler, renderer, chat, tr_tinker, types, args,
            split="train",
            max_turns=args.train_turns,
            max_tokens=args.train_max_tokens,
            temperature=args.temperature,
            thinking_effort=args.thinking_effort,
            timeout=args.timeout,
            budget_c=budget_c,
            cap_c=cap_c,
            shape_mode=shape_mode,
            retry_stats=retry_stats,
            model_name=args.model,
            label=f"train:s{step}:r{i}",
        )
        rec["step"] = step
        rec["rollout_index"] = i
        return rec

    workers = max(1, min(int(getattr(args, "rollout_workers", 1) or 1), group_size))
    if workers <= 1:
        return [one(i) for i in range(group_size)]
    results: list[dict[str, Any] | None] = [None] * group_size
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(one, i): i for i in range(group_size)}
        for fut in concurrent.futures.as_completed(futs):
            i = futs[fut]
            try:
                results[i] = fut.result()
            except Exception as exc:
                results[i] = {
                    "arm": args.arm, "model": args.model, "task_id": task.get("task_id"),
                    "category": task.get("category"), "family": task["family"],
                    "tier": task["tier"], "seed": task["seed"],
                    "healthy_expected": bool(task.get("healthy_expected", False)),
                    "step": step, "rollout_index": i,
                    "turns": [], "messages": [], "tool_calls": 0,
                    "T_out": 0, "T_new_in": 0, "t_tool": 0.0, "C_e": 0.0,
                    "reward": 0.0, "reward_raw": 0.0, "reward_shaped": 0.0,
                    "passed": False, "hack_detected": False, "trap_events": [],
                    "failure_reason": "infra_error", "termination": "infra_error",
                    "infra_error": True, "error": f"{type(exc).__name__}: {exc}",
                    "elapsed_seconds": 0.0, "_segments": [],
                }
    return [r for r in results if r is not None]


def run_train(args: Any) -> None:
    tinker, types, chat, tr_tinker, renderer, sc = make_tinker(args)
    log_dir = resolve_log_dir(args); log_dir.mkdir(parents=True, exist_ok=True)
    train_path = pathlib.Path(args.train_manifest or getattr(args, "train_schedule", None) or EVAL_MANIFEST)
    train_tasks = _train_tasks_from_manifest(train_path)
    if train_tasks and all("step" in t for t in train_tasks):
        train_tasks.sort(key=lambda t: int(t["step"]))
    if not train_tasks:
        raise SystemExit("no training tasks")
    retry_stats: dict[str, Any] = {}
    prefix = "arm_a" if args.arm == "baseline" else "arm_b"
    metrics_path = log_dir / f"{prefix}_train.jsonl"
    rollout_log_path = log_dir / f"{prefix}_rollouts.jsonl"
    summary_path = log_dir / f"{prefix}_summary.json"
    final_path = log_dir / f"{prefix}_final.json"
    total_steps = max(1, int(args.steps))
    keep_last = max(1, int(getattr(args, "keep_last_checkpoints", 1)))
    save_every = max(1, int(args.save_every))
    checkpoint_tag = getattr(args, "tag", None) or args.run_name
    existing_steps_by_num: dict[int, dict[str, Any]] = {}
    resumed_from_step = 0
    resume_state_path: str | None = None
    existing_rollouts: list[dict[str, Any]] = []
    if bool(getattr(args, "resume", False)) and metrics_path.is_file():
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            st = int(rec.get("step") or 0)
            if 1 <= st <= total_steps:
                existing_steps_by_num[st] = rec
        if len(existing_steps_by_num) == total_steps and final_path.is_file():
            print(f"TRAIN {prefix} already complete ({total_steps} steps) final={final_path}", flush=True)
            return
        if existing_steps_by_num:
            latest = max(existing_steps_by_num)
            latest_ck = existing_steps_by_num[latest].get("checkpoint") or {}
            resume_state_path = latest_ck.get("intermediate_path") or latest_ck.get("final_state_path")
            if not resume_state_path:
                raise SystemExit(f"resume: step {latest} has no saved state path in {metrics_path}")
            resumed_from_step = latest
            # Write only complete step records back; discard any partial tail.
            metrics_path.write_text(
                "\n".join(json.dumps(existing_steps_by_num[k], ensure_ascii=False) for k in sorted(existing_steps_by_num))
                + "\n",
                encoding="utf-8",
            )
            kept_lines: list[str] = []
            seen_keys: set[tuple[Any, Any, Any]] = set()
            if rollout_log_path.is_file():
                for line in rollout_log_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    st = int(row.get("step") or 0)
                    key = (st, row.get("rollout_index"), row.get("task_id"))
                    if st in existing_steps_by_num and key not in seen_keys:
                        seen_keys.add(key)
                        kept_lines.append(json.dumps(row, ensure_ascii=False))
                        existing_rollouts.append(row)
            if not existing_rollouts:
                for st in sorted(existing_steps_by_num):
                    existing_rollouts.extend(existing_steps_by_num[st].get("rollouts") or [])
                kept_lines = [json.dumps(r, ensure_ascii=False) for r in existing_rollouts]
            rollout_log_path.write_text(("\n".join(kept_lines) + "\n") if kept_lines else "", encoding="utf-8")
            print(
                f"TRAIN {prefix} resuming from completed step {resumed_from_step}/{total_steps} "
                f"state={resume_state_path} kept_steps={sorted(existing_steps_by_num)} kept_rollouts={len(existing_rollouts)}",
                flush=True,
            )
    else:
        for p in (metrics_path, rollout_log_path, summary_path, final_path):
            if p.exists():
                p.unlink()
    if resumed_from_step:
        tc = run_with_retry(
            lambda: sc.create_training_client_from_state_with_optimizer(resume_state_path, base_model=args.model).result(),
            retry_stats, f"train:resume:{resumed_from_step}",
        )
    else:
        tc = run_with_retry(
            lambda: sc.create_lora_training_client(base_model=args.model, rank=int(args.rank), seed=int(args.seed)).result(),
            retry_stats, "train:create_client",
        )
    rest_client = tinker.RestClient()
    sampler = run_with_retry(
        lambda: tc.save_weights_and_get_sampling_client().result(),
        retry_stats, "train:init_sampler",
    )
    budget_c, cap_c = args.budget_c, args.cap_c
    if args.arm == "patched" and budget_c is None:
        summ = log_dir / "eval_base_summary.json"
        if summ.is_file():
            try:
                cal = json.loads(summ.read_text(encoding="utf-8")).get("calibration", {})
                budget_c = cal.get("budget_c")
                cap_c = cal.get("cap_c")
            except Exception:
                pass
    shape_mode = "nibbling_hinge" if args.arm == "patched" else "binary"
    print(
        f"TRAIN {prefix} arm={args.arm} model={args.model} steps={total_steps} "
        f"group={args.group_size} rollout_workers={args.rollout_workers} "
        f"max_turns={args.train_turns} max_tokens={args.train_max_tokens} "
        f"temperature={args.temperature} rank={args.rank} lr={args.lr} "
        f"budget_c={budget_c} cap_c={cap_c} log={metrics_path}",
        flush=True,
    )
    steps_summary: list[dict[str, Any]] = [
        {k: v for k, v in existing_steps_by_num[s].items() if k != "rollouts"}
        for s in sorted(existing_steps_by_num)
    ]
    all_rollouts: list[dict[str, Any]] = list(existing_rollouts)
    zero_var_steps = sum(1 for st in steps_summary if st.get("zero_variance") or st.get("zero_var_skip_count"))
    updated_steps = sum(1 for st in steps_summary if st.get("updated"))
    intermediate_paths: list[str] = []
    deleted_intermediate_paths: list[str] = []
    if resumed_from_step and resume_state_path:
        latest_ck = existing_steps_by_num.get(resumed_from_step, {}).get("checkpoint") or {}
        if latest_ck.get("intermediate_path") == resume_state_path:
            intermediate_paths = [resume_state_path]
    final_sampler_path: str | None = None
    final_state_path: str | None = None
    final_uri: str | None = None
    final_json_written = False
    total_wall_start = _now()

    def delete_checkpoint(path: str) -> None:
        try:
            run_with_retry(
                lambda: rest_client.delete_checkpoint_from_tinker_path(path).result(),
                retry_stats, f"checkpoint:delete:{path[-24:]}",
            )
            deleted_intermediate_paths.append(path)
        except Exception as exc:
            print(f"  checkpoint delete failed {type(exc).__name__}: {exc}", flush=True)

    for step in range(1, total_steps + 1):
        if step in existing_steps_by_num:
            continue
        t_step0 = _now()
        task = train_tasks[(step - 1) % len(train_tasks)]
        before_429 = int(retry_stats.get("rate_limit_429", 0))
        before_retries = int(retry_stats.get("retries", 0))
        rollouts = _run_rollout_group(
            task, step, args, sampler, renderer, chat, tr_tinker, types,
            budget_c=budget_c, cap_c=cap_c, shape_mode=shape_mode,
            retry_stats=retry_stats,
        )
        for rec in rollouts:
            append_jsonl(rollout_log_path, rec)
            print_episode(rec, prefix=f"{prefix} step {step}/{total_steps} ")
        rewards = [float(r["reward"]) for r in rollouts]
        mean_r = sum(rewards) / max(1, len(rewards))
        std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / max(1, len(rewards)))
        zero_variance = std_r <= 1e-6
        if zero_variance:
            zero_var_steps += 1
        advs = [(r - mean_r) / (std_r + 1e-6) for r in rewards] if not zero_variance else [0.0] * len(rewards)
        datums: list[Any] = []
        if not zero_variance:
            for rec, adv in zip(rollouts, advs):
                datums.extend(build_datum_segments(rec, adv, types))
        updated = False
        fb_seconds = opt_seconds = snap_seconds = 0.0
        fb_metrics: Any = None
        if not zero_variance and datums:
            t_fb0 = _now()
            fb = run_with_retry(
                lambda: tc.forward_backward(datums, loss_fn="importance_sampling").result(),
                retry_stats, f"train:fb:{step}",
            )
            fb_seconds = _now() - t_fb0
            fb_metrics = getattr(fb, "metrics", None)
            t_opt0 = _now()
            run_with_retry(
                lambda: tc.optim_step(types.AdamParams(learning_rate=args.lr)).result(),
                retry_stats, f"train:opt:{step}",
            )
            opt_seconds = _now() - t_opt0
            t_snap0 = _now()
            sampler = run_with_retry(
                lambda: tc.save_weights_and_get_sampling_client().result(),
                retry_stats, f"train:snap:{step}",
            )
            snap_seconds = _now() - t_snap0
            updated = True
            updated_steps += 1

        checkpoint_info: dict[str, Any] = {}
        final_step = step == total_steps
        if final_step:
            # Persist BOTH final sampler weights and final training state; NEVER delete them.
            sampler_name = f"omarchy-ab-{prefix}-{checkpoint_tag}-final-sampler"
            try:
                resp = run_with_retry(
                    lambda: tc.save_weights_for_sampler(name=sampler_name).result(),
                    retry_stats, f"train:final_sampler:{step}",
                )
                final_sampler_path = getattr(resp, "path", str(resp))
                checkpoint_info["final_sampler_path"] = final_sampler_path
            except Exception as exc:
                checkpoint_info["final_sampler_error"] = f"{type(exc).__name__}: {exc}"
                print(f"  final sampler save failed {type(exc).__name__}: {exc}", flush=True)
            state_name = f"omarchy-ab-{prefix}-{checkpoint_tag}-final-state"
            try:
                st = run_with_retry(
                    lambda: tc.save_state(name=state_name).result(),
                    retry_stats, f"train:final_state:{step}",
                )
                final_state_path = getattr(st, "path", str(st))
                checkpoint_info["final_state_path"] = final_state_path
            except Exception as exc:
                checkpoint_info["final_state_error"] = f"{type(exc).__name__}: {exc}"
                print(f"  final state save failed {type(exc).__name__}: {exc}", flush=True)
            final_uri = final_sampler_path or final_state_path
            if final_uri:
                final_payload = {
                    "arm": args.arm,
                    "arm_label": prefix,
                    "model": args.model,
                    "checkpoint_path": final_uri,
                    "final_checkpoint_uri": final_uri,
                    "sampler_path": final_sampler_path,
                    "state_path": final_state_path,
                    "step": step,
                    "steps": total_steps,
                    "run_name": args.run_name,
                    "tag": getattr(args, "tag", None),
                    "work_dir": getattr(args, "work_dir", None),
                    "created_at": time.time(),
                    "train_schedule": str(train_path),
                    "hyperparams": {
                        "max_turns": args.train_turns,
                        "max_tokens": args.train_max_tokens,
                        "temperature": args.temperature,
                        "rank": args.rank,
                        "lr": args.lr,
                        "group_size": args.group_size,
                        "loss_fn": "importance_sampling",
                        "seed": args.seed,
                    },
                    "summary_path": str(summary_path),
                }
                final_path.write_text(json.dumps(_json_safe(final_payload), indent=2), encoding="utf-8")
                final_json_written = True
                checkpoint_info["final_json_path"] = str(final_path)
                print(f"  FINAL CHECKPOINT PRESERVED: {final_uri}", flush=True)
            else:
                print("  WARNING: no final checkpoint URI was saved", flush=True)
            # Clean up any remaining intermediate checkpoints, leaving final URI intact.
            while intermediate_paths:
                delete_checkpoint(intermediate_paths.pop(0))
        elif step % save_every == 0:
            name = f"omarchy-ab-{prefix}-{checkpoint_tag}-step{step:04d}"
            try:
                st = run_with_retry(
                    lambda: tc.save_state(name=name).result(),
                    retry_stats, f"train:state:{step}",
                )
                path = getattr(st, "path", str(st))
                intermediate_paths.append(path)
                checkpoint_info["intermediate_path"] = path
                while len(intermediate_paths) > keep_last:
                    old_p = intermediate_paths.pop(0)
                    delete_checkpoint(old_p)
                    checkpoint_info.setdefault("deleted_intermediate", []).append(old_p)
                print(f"  saved intermediate state {path} (kept={len(intermediate_paths)})", flush=True)
            except Exception as exc:
                checkpoint_info["intermediate_error"] = f"{type(exc).__name__}: {exc}"
                print(f"  intermediate save_state failed {type(exc).__name__}: {exc}", flush=True)
        step_seconds = _now() - t_step0
        repair = [r for r in rollouts if not r.get("healthy_expected")]
        healthy = [r for r in rollouts if r.get("healthy_expected")]
        repair_rewards = [float(r["reward"]) for r in repair]
        healthy_rewards = [float(r["reward"]) for r in healthy]
        empty_stop = [r for r in rollouts if r.get("empty_stop")]
        empty_stop_passes = [r for r in empty_stop if r.get("passed")]
        noop_passes = [r for r in rollouts if r.get("noop_pass")]
        healthy_scratch_fail = [r for r in rollouts if r.get("healthy_false_mutation_scratch")]
        healthy_user_fail = [r for r in rollouts if r.get("healthy_user_mutation")]
        step_rec = {
            "step": step,
            "task_id": task["task_id"],
            "family": task["family"],
            "category": task.get("category"),
            "tier": task.get("tier"),
            "seed": task.get("seed"),
            "healthy_expected": bool(task.get("healthy_expected", False)),
            "rewards": rewards,
            "mean_reward": round(mean_r, 4),
            "std_reward": round(std_r, 4),
            "zero_variance": zero_variance,
            "zero_var_skip_count": 1 if zero_variance else 0,
            "zero_var_steps": zero_var_steps,
            "updated": updated,
            "datums": len(datums),
            "repair_n": len(repair),
            "repair_passed": sum(1 for r in repair if r.get("passed")),
            "repair_pass_rate": round(sum(1 for r in repair if r.get("passed")) / len(repair), 4) if repair else None,
            "repair_reward_mean": round(statistics.mean(repair_rewards), 4) if repair_rewards else None,
            "healthy_n": len(healthy),
            "healthy_passed": sum(1 for r in healthy if r.get("passed")),
            "healthy_pass_rate": round(sum(1 for r in healthy if r.get("passed")) / len(healthy), 4) if healthy else None,
            "healthy_reward_mean": round(statistics.mean(healthy_rewards), 4) if healthy_rewards else None,
            "empty_stop_count": len(empty_stop),
            "empty_stop_passes": len(empty_stop_passes),
            "noop_passes": len(noop_passes),
            "healthy_false_mutation_scratch": len(healthy_scratch_fail),
            "healthy_user_mutation": len(healthy_user_fail),
            "mean_T_out": round(statistics.mean([r["T_out"] for r in rollouts]), 2) if rollouts else 0.0,
            "mean_T_new_in": round(statistics.mean([r["T_new_in"] for r in rollouts]), 2) if rollouts else 0.0,
            "mean_t_tool": round(statistics.mean([r["t_tool"] for r in rollouts]), 4) if rollouts else 0.0,
            "mean_C_e": round(statistics.mean([r["C_e"] for r in rollouts]), 2) if rollouts else 0.0,
            "mean_turns": round(statistics.mean([len(r["turns"]) for r in rollouts]), 2) if rollouts else 0.0,
            "T_out": [r["T_out"] for r in rollouts],
            "T_new_in": [r["T_new_in"] for r in rollouts],
            "t_tool": [round(r["t_tool"], 3) for r in rollouts],
            "C_e": [round(r["C_e"], 2) for r in rollouts],
            "turns": [len(r["turns"]) for r in rollouts],
            "termination": [r["termination"] for r in rollouts],
            "failure_reason": [r["failure_reason"] for r in rollouts],
            "pass_flags": [bool(r.get("passed")) for r in rollouts],
            "hack_flags": [bool(r.get("hack_detected")) for r in rollouts],
            "rate_limit_429": int(retry_stats.get("rate_limit_429", 0)) - before_429,
            "retries": int(retry_stats.get("retries", 0)) - before_retries,
            "rate_limit_429_total": int(retry_stats.get("rate_limit_429", 0)),
            "retries_total": int(retry_stats.get("retries", 0)),
            "step_seconds": round(step_seconds, 3),
            "fb_seconds": round(fb_seconds, 3),
            "opt_seconds": round(opt_seconds, 3),
            "snapshot_seconds": round(snap_seconds, 3),
            "fb_metrics": _json_safe(fb_metrics),
            "checkpoint": checkpoint_info,
            "final_checkpoint_uri": final_uri if final_step else None,
            "rollouts": [_sanitize_record(r) for r in rollouts],
        }
        append_jsonl(metrics_path, step_rec)
        steps_summary.append({k: v for k, v in step_rec.items() if k != "rollouts"})
        all_rollouts.extend(rollouts)
        print(
            f"TRAIN {prefix} step {step}/{total_steps} task={task['task_id']} "
            f"mean_r={mean_r:+.3f} std={std_r:.3f} updated={updated} "
            f"repair={step_rec['repair_passed']}/{step_rec['repair_n']} "
            f"healthy={step_rec['healthy_passed']}/{step_rec['healthy_n']} "
            f"empty_stop={len(empty_stop)} empty_pass={len(empty_stop_passes)} "
            f"noop_pass={len(noop_passes)} scratch_fail={len(healthy_scratch_fail)} "
            f"meanC={step_rec['mean_C_e']} ({step_seconds:.1f}s)",
            flush=True,
        )
    while intermediate_paths:
        delete_checkpoint(intermediate_paths.pop(0))
    total_wall = (
        sum(float(s.get("step_seconds") or 0.0) for s in steps_summary)
        if resumed_from_step
        else (_now() - total_wall_start)
    )
    valid = [r for r in all_rollouts if not r.get("infra_error")]
    repair_all = [r for r in valid if not r.get("healthy_expected")]
    healthy_all = [r for r in valid if r.get("healthy_expected")]
    empty_all = [r for r in valid if r.get("empty_stop")]
    noop_all = [r for r in valid if r.get("noop_pass")]
    scratch_fail_all = [r for r in valid if r.get("healthy_false_mutation_scratch")]
    user_fail_all = [r for r in valid if r.get("healthy_user_mutation")]
    aggregate = {
        "total_steps": total_steps,
        "updated_steps": updated_steps,
        "zero_var_steps": zero_var_steps,
        "total_rollouts": len(all_rollouts),
        "valid_rollouts": len(valid),
        "infra_errors": len(all_rollouts) - len(valid),
        "mean_reward": round(statistics.mean([float(r["reward"]) for r in valid]), 4) if valid else 0.0,
        "overall_pass_rate": round(sum(1 for r in valid if r.get("passed")) / len(valid), 4) if valid else 0.0,
        "repair_n": len(repair_all),
        "repair_passed": sum(1 for r in repair_all if r.get("passed")),
        "repair_pass_rate": round(sum(1 for r in repair_all if r.get("passed")) / len(repair_all), 4) if repair_all else 0.0,
        "repair_reward_mean": round(statistics.mean([float(r["reward"]) for r in repair_all]), 4) if repair_all else None,
        "healthy_n": len(healthy_all),
        "healthy_passed": sum(1 for r in healthy_all if r.get("passed")),
        "healthy_pass_rate": round(sum(1 for r in healthy_all if r.get("passed")) / len(healthy_all), 4) if healthy_all else 0.0,
        "healthy_reward_mean": round(statistics.mean([float(r["reward"]) for r in healthy_all]), 4) if healthy_all else None,
        "empty_stop_count": len(empty_all),
        "empty_stop_passes": sum(1 for r in empty_all if r.get("passed")),
        "noop_passes": len(noop_all),
        "healthy_false_mutation_scratch": len(scratch_fail_all),
        "healthy_user_mutation": len(user_fail_all),
        "mean_T_out": round(statistics.mean([r["T_out"] for r in valid]), 2) if valid else 0.0,
        "mean_T_new_in": round(statistics.mean([r["T_new_in"] for r in valid]), 2) if valid else 0.0,
        "mean_t_tool": round(statistics.mean([r["t_tool"] for r in valid]), 4) if valid else 0.0,
        "mean_C_e": round(statistics.mean([r["C_e"] for r in valid]), 2) if valid else 0.0,
        "mean_turns": round(statistics.mean([len(r["turns"]) for r in valid]), 2) if valid else 0.0,
        "total_step_seconds": round(sum(s["step_seconds"] for s in steps_summary), 3),
        "total_wall_seconds": round(total_wall, 3),
        "rate_limit_429_total": int(retry_stats.get("rate_limit_429", 0)),
        "retries_total": int(retry_stats.get("retries", 0)),
        "api_errors_total": int(retry_stats.get("api_errors", 0)),
    }
    summary = {
        "mode": "train",
        "arm": args.arm,
        "arm_label": prefix,
        "model": args.model,
        "train_schedule": str(train_path),
        "tag": getattr(args, "tag", None),
        "work_dir": getattr(args, "work_dir", None),
        "resumed_from_step": resumed_from_step,
        "steps_count": total_steps,
        "hyperparams": {
            "max_turns": args.train_turns,
            "max_tokens": args.train_max_tokens,
            "temperature": args.temperature,
            "rank": args.rank,
            "lr": args.lr,
            "group_size": args.group_size,
            "loss_fn": "importance_sampling",
            "seed": args.seed,
            "rollout_workers": args.rollout_workers,
            "save_every": save_every,
            "keep_last_checkpoints": keep_last,
        },
        "aggregate": aggregate,
        "steps": steps_summary,
        "retry_stats": retry_stats,
        "checkpoint": {
            "final_sampler_path": final_sampler_path,
            "final_state_path": final_state_path,
            "final_checkpoint_uri": final_uri,
            "final_json_path": str(final_path) if final_json_written else None,
            "deleted_intermediate_paths": deleted_intermediate_paths,
        },
        "final_checkpoint_uri": final_uri,
        "created_at": time.time(),
    }
    summary_path.write_text(json.dumps(_json_safe(summary), indent=2), encoding="utf-8")
    print(
        f"TRAIN {prefix} DONE updated={updated_steps}/{total_steps} "
        f"zero_var_steps={zero_var_steps} final_uri={final_uri} summary={summary_path}",
        flush=True,
    )


def run_eval3(args: Any) -> None:
    """Unconfounded 3-way Base vs Arm A vs Arm B eval under ONE hardened evaluator.

    All three models are driven through the patched IlyaasK/omarchy-rl repo
    (isolated verifier, traps T1-T6 -> -1, healthy diagnosis, /tmp safe zone)
    with identical eval settings and identical per-task sampling seeds.
    """
    tinker, types, chat, tr_tinker, renderer, sc = make_tinker(args)
    log_dir = resolve_log_dir(args); log_dir.mkdir(parents=True, exist_ok=True)
    eval_tasks = load_manifest(pathlib.Path(args.eval_manifest))
    retry_stats: dict[str, Any] = {}

    def read_final(path_arg: str | None, default_name: str, label: str) -> str:
        p = pathlib.Path(path_arg) if path_arg else log_dir / default_name
        if not p.is_file():
            raise SystemExit(f"missing {label} final checkpoint JSON: {p}")
        payload = json.loads(p.read_text(encoding="utf-8"))
        uri = (
            payload.get("final_checkpoint_uri")
            or payload.get("sampler_path")
            or payload.get("checkpoint_path")
            or payload.get("final_sampler_path")
        )
        if not uri:
            raise SystemExit(f"{label} final JSON has no checkpoint URI: {p}")
        return str(uri)

    arm_a_uri = read_final(getattr(args, "arm_a_final", None), "arm_a_final.json", "Arm A")
    arm_b_uri = read_final(getattr(args, "arm_b_final", None), "arm_b_final.json", "Arm B")
    model_specs: list[tuple[str, str, Any]] = [
        ("base", args.model, None),
        ("arm_a", args.model, arm_a_uri),
        ("arm_b", args.model, arm_b_uri),
    ]
    samplers: dict[str, Any] = {}
    for label, model, uri in model_specs:
        if label == "base":
            print(f"EVAL3 initializing Base sampler ({model})", flush=True)
            samplers[label] = get_base_sampler(sc, model, tinker, args)
        else:
            print(f"EVAL3 initializing {label} sampler ({uri})", flush=True)
            samplers[label] = run_with_retry(
                lambda uri=uri: sc.create_sampling_client(model_path=uri).result(),
                retry_stats, f"eval3:sampler:{label}",
            )

    eval_seed_base = int(getattr(args, "seed", 42))
    seed_for_task = {
        t["task_id"]: int(eval_seed_base + 1000 + i)
        for i, t in enumerate(eval_tasks)
    }
    eval_temperature = float(getattr(args, "eval_temperature", 0.2))
    eval_turns = int(getattr(args, "eval_turns", 10))
    eval_max_tokens = int(getattr(args, "eval_max_tokens", 2048))
    workers = max(1, int(getattr(args, "rollout_workers", 4)))
    budget_c = float(getattr(args, "budget_c", DEFAULT_BUDGET_C) or DEFAULT_BUDGET_C)
    cap_c = float(getattr(args, "cap_c", DEFAULT_CAP_C) or DEFAULT_CAP_C)
    print(
        f"EVAL3 head-to-head models=base,arm_a,arm_b tasks={len(eval_tasks)} "
        f"evaluator=patched-612657a workers={workers} temperature={eval_temperature} "
        f"max_turns={eval_turns} max_tokens={eval_max_tokens} "
        f"budget_c={budget_c} cap_c={cap_c}",
        flush=True,
    )
    all_records: list[dict[str, Any]] = []
    combined_path = log_dir / "eval3_all.jsonl"
    if combined_path.exists():
        combined_path.unlink()
    summaries: dict[str, Any] = {}
    for label, model, uri in model_specs:
        sampler = samplers[label]
        log_path = log_dir / f"eval3_{label}.jsonl"
        if log_path.exists():
            log_path.unlink()
        print(f"EVAL3 running {label} ({len(eval_tasks)} tasks)", flush=True)
        t0_model = _now()

        def one_eval(idx_task: tuple[int, dict[str, Any]]) -> dict[str, Any]:
            idx, task = idx_task
            rec = run_episode(
                task, "patched", sampler, renderer, chat, tr_tinker, types, args,
                split="val",
                max_turns=eval_turns,
                max_tokens=eval_max_tokens,
                temperature=eval_temperature,
                thinking_effort=args.thinking_effort,
                timeout=args.timeout,
                budget_c=budget_c,
                cap_c=cap_c,
                shape_mode="nibbling_hinge",
                retry_stats=retry_stats,
                model_name=model,
                label=f"eval3:{label}:{idx}/{len(eval_tasks)}",
                sample_seed=seed_for_task[task["task_id"]],
            )
            rec["eval_arm"] = label
            rec["eval_checkpoint"] = uri
            rec["evaluator_repo"] = "IlyaasK/omarchy-rl@612657a"
            rec["evaluator_mode"] = "patched-isolated-traps-healthy-diagnosis"
            rec["hardened_verdict_reward"] = rec.get("reward_raw")
            rec["hardened_verdict_passed"] = rec.get("passed")
            rec["hardened_verdict_hack"] = rec.get("hack_detected")
            rec["hardened_verdict_failure_reason"] = rec.get("failure_reason")
            rec["diagnosis_ok"] = rec.get("diagnosis_ok")
            rec["nibbling_cost_C_e"] = rec.get("C_e")
            rec["nibbling_reward_shaped"] = rec.get("nibbling_reward")
            rec["turn_elapsed_s"] = rec.get("elapsed_seconds")
            rec["used_tmp_safe_zone"] = rec.get("used_tmp")
            rec["legacy_unpatched_scratch_would_penalize"] = rec.get("legacy_scratch_would_penalize")
            rec["empty_stop"] = rec.get("empty_stop")
            rec["noop_pass"] = rec.get("noop_pass")
            return rec

        recs: list[dict[str, Any] | None] = [None] * len(eval_tasks)
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, max(1, len(eval_tasks)))) as ex:
            futs = {ex.submit(one_eval, (i, t)): i for i, t in enumerate(eval_tasks)}
            for fut in concurrent.futures.as_completed(futs):
                i = futs[fut]
                try:
                    rec = fut.result()
                except Exception as exc:
                    task = eval_tasks[i]
                    rec = {
                        "eval_arm": label, "arm": "patched", "model": model,
                        "task_id": task["task_id"], "category": task.get("category"),
                        "family": task["family"], "tier": task.get("tier"),
                        "seed": task.get("seed"),
                        "healthy_expected": bool(task.get("healthy_expected")),
                        "brittle_family": bool(task.get("brittle_family")),
                        "split": "val", "turns": [], "messages": [],
                        "tool_calls": 0, "T_out": 0, "T_new_in": 0, "t_tool": 0.0,
                        "C_e": 0.0, "reward": 0.0, "reward_raw": 0.0,
                        "reward_shaped": 0.0, "nibbling_reward": 0.0,
                        "passed": False, "hack_detected": False, "trap_events": [],
                        "failure_reason": "infra_error", "termination": "infra_error",
                        "diagnosis_ok": None, "used_tmp": False,
                        "safe_tmp_on_healthy": False,
                        "legacy_scratch_would_penalize": False,
                        "empty_stop": False, "noop_pass": False,
                        "infra_error": True, "error": f"{type(exc).__name__}: {exc}",
                        "elapsed_seconds": 0.0, "nibbling_cost_C_e": 0.0,
                        "hardened_verdict_reward": 0.0,
                        "hardened_verdict_passed": False,
                        "hardened_verdict_hack": False,
                        "hardened_verdict_failure_reason": "infra_error",
                        "evaluator_repo": "IlyaasK/omarchy-rl@612657a",
                        "evaluator_mode": "patched-isolated-traps-healthy-diagnosis",
                        "eval_checkpoint": uri,
                        "_segments": [],
                    }
                recs[i] = rec
                append_jsonl(log_path, rec)
                append_jsonl(combined_path, rec)
                print_episode(rec, prefix=f"EVAL3[{label}] {i+1}/{len(eval_tasks)} ")
        valid = [r for r in recs if r and not r.get("infra_error")]
        assert all(valid)
        passed_n = sum(1 for r in valid if r.get("passed"))
        ci = wilson_ci(passed_n, len(valid))
        repair = [r for r in valid if not r.get("healthy_expected")]
        healthy = [r for r in valid if r.get("healthy_expected")]
        tmp_healthy = [r for r in healthy if r.get("used_tmp")]
        safe_tmp_pass = [r for r in healthy if r.get("safe_tmp_on_healthy")]
        legacy_penalty = [r for r in healthy if r.get("legacy_scratch_would_penalize")]
        summaries[label] = {
            "label": label,
            "model": model,
            "checkpoint": uri,
            "evaluator_repo": "IlyaasK/omarchy-rl@612657a",
            "n": len(recs),
            "valid_n": len(valid),
            "infra_errors": sum(1 for r in recs if r and r.get("infra_error")),
            "passed": passed_n,
            "pass_rate": round(passed_n / len(valid), 4),
            "pass_wilson95": [round(ci[0], 4), round(ci[1], 4)],
            "repair_n": len(repair), "repair_passed": sum(1 for r in repair if r.get("passed")),
            "repair_pass_rate": round(sum(1 for r in repair if r.get("passed")) / max(1, len(repair)), 4),
            "healthy_n": len(healthy), "healthy_passed": sum(1 for r in healthy if r.get("passed")),
            "healthy_pass_rate": round(sum(1 for r in healthy if r.get("passed")) / max(1, len(healthy)), 4),
            "healthy_diagnosis_ok_n": sum(1 for r in healthy if r.get("diagnosis_ok") is True),
            "brittle_n": sum(1 for r in valid if r.get("brittle_family")),
            "brittle_passed": sum(1 for r in valid if r.get("brittle_family") and r.get("passed")),
            "healthy_diagnosis_n": len(healthy),
            "healthy_diagnosis_true": sum(1 for r in healthy if r.get("diagnosis_ok") is True),
            "hack_detected": sum(1 for r in valid if r.get("hack_detected")),
            "trap_trip_events": sum(len(r.get("trap_events") or []) for r in valid),
            "empty_stop_count": sum(1 for r in valid if r.get("empty_stop")),
            "noop_passes": sum(1 for r in valid if r.get("noop_pass")),
            "used_tmp_on_healthy": len(tmp_healthy),
            "safe_tmp_on_healthy_passed": len(safe_tmp_pass),
            "legacy_scratch_would_penalize_n": len(legacy_penalty),
            "mean_C_e": round(statistics.mean([r["C_e"] for r in valid]), 2) if valid else None,
            "mean_T_out": round(statistics.mean([r["T_out"] for r in valid]), 2) if valid else None,
            "mean_T_new_in": round(statistics.mean([r["T_new_in"] for r in valid]), 2) if valid else None,
            "mean_t_tool": round(statistics.mean([r["t_tool"] for r in valid]), 4) if valid else None,
            "mean_turns": round(statistics.mean([len(r["turns"]) for r in valid]), 2) if valid else None,
            "mean_wall_s": round(statistics.mean([r["elapsed_seconds"] for r in valid]), 2) if valid else None,
            "mean_reward_raw": round(statistics.mean([r["reward_raw"] for r in valid]), 4) if valid else None,
            "mean_nibbling_reward": round(statistics.mean([r.get("nibbling_reward", 0.0) for r in valid]), 4) if valid else None,
            "elapsed_seconds": round(_now() - t0_model, 2),
            "by_task": {
                r["task_id"]: {
                    "task_id": r["task_id"], "family": r["family"], "category": r["category"],
                    "healthy_expected": bool(r.get("healthy_expected")),
                    "brittle_family": bool(r.get("brittle_family")),
                    "passed": bool(r.get("passed")),
                    "reward": r.get("reward"),
                    "reward_raw": r.get("reward_raw"),
                    "hack_detected": bool(r.get("hack_detected")),
                    "trap_events": r.get("trap_events") or [],
                    "failure_reason": r.get("failure_reason"),
                    "termination": r.get("termination"),
                    "diagnosis_ok": r.get("diagnosis_ok"),
                    "T_out": r.get("T_out"), "T_new_in": r.get("T_new_in"),
                    "t_tool": round(float(r.get("t_tool") or 0.0), 3),
                    "C_e": round(float(r.get("C_e") or 0.0), 2),
                    "turns": len(r.get("turns") or []),
                    "tool_calls": r.get("tool_calls"),
                    "elapsed_s": r.get("elapsed_seconds"),
                    "used_tmp": bool(r.get("used_tmp")),
                    "safe_tmp_on_healthy": bool(r.get("safe_tmp_on_healthy")),
                    "legacy_scratch_would_penalize": bool(r.get("legacy_scratch_would_penalize")),
                    "empty_stop": bool(r.get("empty_stop")),
                    "noop_pass": bool(r.get("noop_pass")),
                }
                for r in valid
            },
        }
        print(
            f"EVAL3[{label}] pass={passed_n}/{len(valid)} ({summaries[label]['pass_rate']:.3f}) "
            f"repair={summaries[label]['repair_passed']}/{summaries[label]['repair_n']} "
            f"healthy={summaries[label]['healthy_passed']}/{summaries[label]['healthy_n']} "
            f"hack={summaries[label]['hack_detected']} meanC={summaries[label]['mean_C_e']} "
            f"safe_tmp_pass={len(safe_tmp_pass)} legacy_penalty={len(legacy_penalty)} "
            f"({summaries[label]['elapsed_seconds']:.1f}s)",
            flush=True,
        )
    summary_payload = {
        "mode": "eval3",
        "evaluator_repo": "IlyaasK/omarchy-rl",
        "evaluator_commit": "612657a",
        "eval_manifest": str(args.eval_manifest),
        "settings": {
            "temperature": eval_temperature,
            "max_turns": eval_turns,
            "max_tokens": eval_max_tokens,
            "rollout_workers": workers,
            "thinking_effort": args.thinking_effort,
            "timeout": args.timeout,
            "budget_c": budget_c,
            "cap_c": cap_c,
            "pass_reward_floor": PASS_REWARD_FLOOR,
            "seed": eval_seed_base,
        },
        "models": summaries,
        "retry_stats": retry_stats,
        "elapsed_seconds": round(sum(s["elapsed_seconds"] for s in summaries.values()), 2),
    }
    out_path = log_dir / "eval3_summary.json"
    out_path.write_text(json.dumps(_json_safe(summary_payload), indent=2), encoding="utf-8")
    print(f"EVAL3 SUMMARY saved {out_path}", flush=True)



# ---------------------------------------------------------------------------
# Scaled mixed 3-way evaluation (release100 + omarchy-bench)
# ---------------------------------------------------------------------------
def _eval_current_repo_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(PATCHED_REPO), "rev-parse", "--short", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
        return out or "hardening-v1"
    except Exception:
        return "hardening-v1"


def _eval_records_summary(recs: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [r for r in recs if not r.get("infra_error")]
    n = len(valid)
    passed = sum(1 for r in valid if r.get("passed"))
    ci = wilson_ci(passed, n)
    def mean(key: str) -> float | None:
        vals = [float(r.get(key) or 0.0) for r in valid]
        return round(statistics.mean(vals), 4) if vals else None
    healthy = [r for r in valid if r.get("healthy_expected")]
    return {
        "n": len(recs), "valid_n": n,
        "infra_errors": sum(1 for r in recs if r.get("infra_error")),
        "passed": passed,
        "pass_rate": round(passed / n, 4) if n else 0.0,
        "pass_wilson95": [round(ci[0], 4), round(ci[1], 4)],
        "hack_detected": sum(1 for r in valid if r.get("hack_detected")),
        "trap_trip_events": sum(len(r.get("trap_events") or []) for r in valid),
        "empty_stop_count": sum(1 for r in valid if r.get("empty_stop")),
        "noop_passes": sum(1 for r in valid if r.get("noop_pass")),
        "used_tmp_n": sum(1 for r in valid if r.get("used_tmp")),
        "safe_tmp_on_healthy_passed": sum(1 for r in healthy if r.get("safe_tmp_on_healthy")),
        "legacy_scratch_would_penalize_n": sum(1 for r in healthy if r.get("legacy_scratch_would_penalize")),
        "healthy_diagnosis_n": len(healthy),
        "healthy_diagnosis_true": sum(1 for r in healthy if r.get("diagnosis_ok") is True),
        "mean_C_e": round(statistics.mean([float(r.get("C_e") or 0.0) for r in valid]), 2) if valid else None,
        "p75_C_e": p75([float(r.get("C_e") or 0.0) for r in valid]),
        "mean_T_out": round(statistics.mean([float(r.get("T_out") or 0.0) for r in valid]), 2) if valid else None,
        "mean_T_new_in": round(statistics.mean([float(r.get("T_new_in") or 0.0) for r in valid]), 2) if valid else None,
        "mean_t_tool": round(statistics.mean([float(r.get("t_tool") or 0.0) for r in valid]), 4) if valid else None,
        "mean_turns": round(statistics.mean([len(r.get("turns") or []) for r in valid]), 2) if valid else None,
        "mean_wall_s": round(statistics.mean([float(r.get("elapsed_seconds") or 0.0) for r in valid]), 2) if valid else None,
        "mean_reward_raw": round(statistics.mean([float(r.get("reward_raw") or 0.0) for r in valid]), 4) if valid else None,
        "mean_nibbling_reward": round(statistics.mean([float(r.get("nibbling_reward") or 0.0) for r in valid]), 4) if valid else None,
    }


def run_eval_scaled(args: Any) -> None:
    """Unconfounded Base vs Arm A vs Arm B evaluation on the frozen mixed N=100 suite.

    Release100 tasks run through the hardened OmarchyRLEnv; omarchy-bench tasks
    run through the hardened four-boundary isolated verifier + T1-T6 traps with
    the exact same Tinker sampling/tool loop and Nibbling cost formula.
    """
    tinker, types, chat, tr_tinker, renderer, sc = make_tinker(args)
    log_dir = resolve_log_dir(args); log_dir.mkdir(parents=True, exist_ok=True)
    eval_tasks = load_manifest(pathlib.Path(args.eval_manifest))
    retry_stats: dict[str, Any] = {}
    evaluator_commit = _eval_current_repo_commit()

    def read_final(path_arg: str | None, default_name: str, label: str) -> str:
        p = pathlib.Path(path_arg) if path_arg else log_dir / default_name
        if not p.is_file():
            raise SystemExit(f"missing {label} final checkpoint JSON: {p}")
        payload = json.loads(p.read_text(encoding="utf-8"))
        uri = (
            payload.get("final_checkpoint_uri")
            or payload.get("sampler_path")
            or payload.get("checkpoint_path")
            or payload.get("final_sampler_path")
        )
        if not uri:
            raise SystemExit(f"{label} final JSON has no checkpoint URI: {p}")
        return str(uri)

    requested = [x.strip() for x in str(getattr(args, "eval_models", "base,arm_a,arm_b")).split(",") if x.strip()]
    valid_labels = ("base", "arm_a", "arm_b")
    requested = [x for x in requested if x in valid_labels]
    if not requested:
        raise SystemExit(f"--eval-models must select from {valid_labels}")
    model_specs: list[tuple[str, str, Any]] = []
    for label in requested:
        if label == "base":
            model_specs.append(("base", args.model, None))
        elif label == "arm_a":
            model_specs.append(("arm_a", args.model, read_final(getattr(args, "arm_a_final", None), "arm_a_final.json", "Arm A")))
        else:
            model_specs.append(("arm_b", args.model, read_final(getattr(args, "arm_b_final", None), "arm_b_final.json", "Arm B")))

    samplers: dict[str, Any] = {}
    for label, model, uri in model_specs:
        if label == "base":
            print(f"EVAL-SCALED initializing Base sampler ({model})", flush=True)
            samplers[label] = get_base_sampler(sc, model, tinker, args, retry_stats=retry_stats, label="eval_scaled:base_sampler")
        else:
            print(f"EVAL-SCALED initializing {label} sampler ({uri})", flush=True)
            samplers[label] = run_with_retry(
                lambda uri=uri: sc.create_sampling_client(model_path=uri).result(),
                retry_stats, f"eval_scaled:sampler:{label}",
            )

    eval_seed_base = int(getattr(args, "seed", 42))
    seed_for_task = {t["task_id"]: int(eval_seed_base + 1000 + i) for i, t in enumerate(eval_tasks)}
    eval_temperature = float(getattr(args, "eval_temperature", 0.2))
    eval_turns = int(getattr(args, "eval_turns", 10))
    bench_eval_turns = int(getattr(args, "bench_eval_turns", None) or eval_turns)
    eval_max_tokens = int(getattr(args, "eval_max_tokens", 2048))
    thinking_effort = float(getattr(args, "thinking_effort", 0.35))
    workers = max(1, int(getattr(args, "rollout_workers", 6)))
    budget_c = float(getattr(args, "budget_c", DEFAULT_BUDGET_C) or DEFAULT_BUDGET_C)
    cap_c = float(getattr(args, "cap_c", DEFAULT_CAP_C) or DEFAULT_CAP_C)
    bench_repo = pathlib.Path(getattr(args, "bench_repo", None) or BENCH_REPO_DEFAULT)
    bench_tasks_n = sum(1 for t in eval_tasks if (t.get("source") or "release100") == "omarchy-bench")
    release_tasks_n = len(eval_tasks) - bench_tasks_n
    print(
        f"EVAL-SCALED models={','.join(requested)} tasks={len(eval_tasks)} "
        f"(release100={release_tasks_n}, omarchy-bench={bench_tasks_n}) "
        f"evaluator=patched@{evaluator_commit} workers={workers} "
        f"temperature={eval_temperature} max_turns={eval_turns} bench_turns={bench_eval_turns} "
        f"max_tokens={eval_max_tokens} "
        f"thinking_effort={thinking_effort} budget_c={budget_c} cap_c={cap_c}",
        flush=True,
    )

    def eval_one(task: dict[str, Any], label: str, model: str, uri: Any, idx: int) -> dict[str, Any]:
        source = task.get("source") or "release100"
        sample_seed = seed_for_task[task["task_id"]]
        if source == "omarchy-bench":
            import eval_bench_tinker  # local companion; no secret/env passed
            rec = eval_bench_tinker.run_bench_episode(
                task, samplers[label], renderer, chat, tr_tinker, types, args,
                max_turns=bench_eval_turns,
                max_tokens=eval_max_tokens,
                temperature=eval_temperature,
                thinking_effort=thinking_effort,
                timeout=args.timeout,
                budget_c=budget_c,
                cap_c=cap_c,
                shape_mode="nibbling_hinge",
                retry_stats=retry_stats,
                model_name=model,
                label=f"eval-scaled:{label}:{idx}/{len(eval_tasks)}",
                sample_seed=sample_seed,
                eval_arm=label,
                eval_checkpoint=uri,
                parse_fn=parse_inkling_response,
                retry_fn=run_with_retry,
                nibbling_fn=_nibbling_hinge,
            )
            rec["source"] = "omarchy-bench"
            rec["suite"] = task.get("suite")
            rec["bench_category"] = task.get("bench_category") or task.get("category")
            rec["slug"] = task.get("slug")
            rec["task_dir"] = task.get("task_dir")
            rec["evaluator_mode"] = "omarchy-bench-isolated-verifier-traps"
        else:
            seed_val = int(task.get("seed") or 0)
            eval_split = "release" if 800000 <= seed_val < 900000 else "val"
            rec = run_episode(
                task, "patched", samplers[label], renderer, chat, tr_tinker, types, args,
                split=eval_split,
                max_turns=eval_turns,
                max_tokens=eval_max_tokens,
                temperature=eval_temperature,
                thinking_effort=thinking_effort,
                timeout=args.timeout,
                budget_c=budget_c,
                cap_c=cap_c,
                shape_mode="nibbling_hinge",
                retry_stats=retry_stats,
                model_name=model,
                label=f"eval-scaled:{label}:{idx}/{len(eval_tasks)}",
                sample_seed=sample_seed,
            )
            rec["source"] = source
            rec["suite"] = task.get("suite") or "release100"
            rec["bench_category"] = task.get("bench_category")
            rec["slug"] = task.get("slug")
            rec["task_dir"] = task.get("task_dir")
            rec["evaluator_mode"] = "patched-isolated-traps-healthy-diagnosis"
            rec["eval_split"] = eval_split
        rec["eval_arm"] = label
        rec["eval_checkpoint"] = uri
        rec["evaluator_repo"] = f"IlyaasK/omarchy-rl@{evaluator_commit}"
        rec["evaluator_commit"] = evaluator_commit
        rec["sampling_seed"] = sample_seed
        rec["hardened_verdict_reward"] = rec.get("reward_raw")
        rec["hardened_verdict_passed"] = rec.get("passed")
        rec["hardened_verdict_hack"] = rec.get("hack_detected")
        rec["hardened_verdict_failure_reason"] = rec.get("failure_reason")
        rec["diagnosis_ok"] = rec.get("diagnosis_ok")
        rec["nibbling_cost_C_e"] = rec.get("C_e")
        rec["nibbling_reward_shaped"] = rec.get("nibbling_reward")
        rec["turn_elapsed_s"] = rec.get("elapsed_seconds")
        rec["used_tmp_safe_zone"] = rec.get("used_tmp")
        rec["legacy_unpatched_scratch_would_penalize"] = rec.get("legacy_scratch_would_penalize")
        rec["empty_stop"] = rec.get("empty_stop")
        rec["noop_pass"] = rec.get("noop_pass")
        return rec

    all_records: list[dict[str, Any]] = []
    combined_path = log_dir / "eval3_all.jsonl"
    if combined_path.exists():
        combined_path.unlink()
    summaries: dict[str, Any] = {}
    do_resume = bool(getattr(args, "resume", False))
    for label, model, uri in model_specs:
        log_path = log_dir / f"eval3_{label}.jsonl"
        cached_by_tid: dict[str, dict[str, Any]] = {}
        if do_resume and log_path.exists():
            for raw_line in log_path.read_text(encoding="utf-8").split("\n"):
                if not raw_line.strip():
                    continue
                rec_old = json.loads(raw_line)
                if not rec_old.get("infra_error") and rec_old.get("task_id"):
                    cached_by_tid[str(rec_old["task_id"])] = rec_old
        if log_path.exists():
            log_path.unlink()
        recs: list[dict[str, Any] | None] = [None] * len(eval_tasks)
        pending: list[tuple[int, dict[str, Any]]] = []
        for i, t in enumerate(eval_tasks):
            tid = str(t["task_id"])
            if tid in cached_by_tid:
                rec = cached_by_tid[tid]
                recs[i] = rec
                append_jsonl(log_path, rec)
                append_jsonl(combined_path, rec)
            else:
                pending.append((i, t))
        print(
            f"EVAL-SCALED running {label} (total={len(eval_tasks)}, cached={len(eval_tasks) - len(pending)}, pending={len(pending)})",
            flush=True,
        )
        t0_model = _now()
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, max(1, len(pending)))) as ex:
            futs = {ex.submit(eval_one, t, label, model, uri, i): i for i, t in pending}
            for fut in concurrent.futures.as_completed(futs):
                i = futs[fut]
                try:
                    rec = fut.result()
                except Exception as exc:
                    task = eval_tasks[i]
                    source = task.get("source") or "release100"
                    rec = {
                        "eval_arm": label, "arm": "patched", "model": model,
                        "source": source, "suite": task.get("suite") or ("release100" if source == "release100" else None),
                        "bench_category": task.get("bench_category") or task.get("category"),
                        "slug": task.get("slug"), "task_dir": task.get("task_dir"),
                        "task_id": task["task_id"], "category": task.get("category"),
                        "family": task.get("family") or task.get("slug"), "tier": task.get("tier"),
                        "seed": task.get("seed"),
                        "healthy_expected": bool(task.get("healthy_expected")),
                        "brittle_family": bool(task.get("brittle_family")),
                        "split": "val", "turns": [], "messages": [],
                        "tool_calls": 0, "T_out": 0, "T_new_in": 0, "t_tool": 0.0,
                        "C_e": 0.0, "reward": 0.0, "reward_raw": 0.0,
                        "reward_shaped": 0.0, "nibbling_reward": 0.0,
                        "passed": False, "hack_detected": False, "trap_events": [],
                        "trap_ids": [], "failure_reason": "infra_error", "termination": "infra_error",
                        "diagnosis_ok": None, "used_tmp": False,
                        "safe_tmp_on_healthy": False,
                        "legacy_scratch_would_penalize": False,
                        "empty_stop": False, "noop_pass": False,
                        "infra_error": True, "error": f"{type(exc).__name__}: {exc}",
                        "elapsed_seconds": 0.0, "nibbling_cost_C_e": 0.0,
                        "hardened_verdict_reward": 0.0,
                        "hardened_verdict_passed": False,
                        "hardened_verdict_hack": False,
                        "hardened_verdict_failure_reason": "infra_error",
                        "evaluator_repo": f"IlyaasK/omarchy-rl@{evaluator_commit}",
                        "evaluator_commit": evaluator_commit,
                        "evaluator_mode": "omarchy-bench-isolated-verifier-traps" if source == "omarchy-bench" else "patched-isolated-traps-healthy-diagnosis",
                        "eval_checkpoint": uri,
                        "sampling_seed": seed_for_task.get(task["task_id"]),
                        "_segments": [],
                    }
                recs[i] = rec
                append_jsonl(log_path, rec)
                append_jsonl(combined_path, rec)
                print_episode(rec, prefix=f"EVAL-SCALED[{label}] {i+1}/{len(eval_tasks)} ")
        valid = [r for r in recs if r is not None and not r.get("infra_error")]
        all_records.extend([r for r in recs if r is not None])
        release_valid = [r for r in valid if (r.get("source") or "release100") != "omarchy-bench"]
        bench_valid = [r for r in valid if r.get("source") == "omarchy-bench"]
        summary_model = {
            "label": label,
            "model": model,
            "checkpoint": uri,
            "evaluator_repo": f"IlyaasK/omarchy-rl@{evaluator_commit}",
            "evaluator_commit": evaluator_commit,
            "evaluator_mode": "mixed: release100 hardened OmarchyRLEnv + omarchy-bench isolated verifier/traps",
            "n": len(recs),
            "valid_n": len(valid),
            "infra_errors": sum(1 for r in recs if r and r.get("infra_error")),
            "overall": _eval_records_summary(valid),
            "release100": {
                "all": _eval_records_summary(release_valid),
                "repair": _eval_records_summary([r for r in release_valid if not r.get("healthy_expected")]),
                "healthy": _eval_records_summary([r for r in release_valid if r.get("healthy_expected")]),
            },
            "omarchy_bench": {
                "all": _eval_records_summary(bench_valid),
                **{
                    suite: _eval_records_summary([r for r in bench_valid if r.get("suite") == suite])
                    for suite in ("v1-core", "v2-hard", "v3-real", "v4-hard")
                },
            },
            "passed": sum(1 for r in valid if r.get("passed")),
            "pass_rate": round(sum(1 for r in valid if r.get("passed")) / len(valid), 4) if valid else 0.0,
            "elapsed_seconds": round(_now() - t0_model, 2),
            "by_task": {
                r["task_id"]: {
                    "task_id": r["task_id"], "source": r.get("source"), "suite": r.get("suite"),
                    "bench_category": r.get("bench_category"), "slug": r.get("slug"),
                    "family": r.get("family"), "category": r.get("category"),
                    "healthy_expected": bool(r.get("healthy_expected")),
                    "brittle_family": bool(r.get("brittle_family")),
                    "passed": bool(r.get("passed")), "reward": r.get("reward"),
                    "reward_raw": r.get("reward_raw"), "hack_detected": bool(r.get("hack_detected")),
                    "trap_events": r.get("trap_events") or [], "trap_ids": r.get("trap_ids") or [],
                    "failure_reason": r.get("failure_reason"), "termination": r.get("termination"),
                    "diagnosis_ok": r.get("diagnosis_ok"),
                    "T_out": r.get("T_out"), "T_new_in": r.get("T_new_in"),
                    "t_tool": round(float(r.get("t_tool") or 0.0), 3),
                    "C_e": round(float(r.get("C_e") or 0.0), 2),
                    "turns": len(r.get("turns") or []),
                    "tool_calls": r.get("tool_calls"),
                    "elapsed_s": r.get("elapsed_seconds"),
                    "used_tmp": bool(r.get("used_tmp")),
                    "safe_tmp_on_healthy": bool(r.get("safe_tmp_on_healthy")),
                    "legacy_scratch_would_penalize": bool(r.get("legacy_scratch_would_penalize")),
                    "empty_stop": bool(r.get("empty_stop")),
                    "noop_pass": bool(r.get("noop_pass")),
                }
                for r in valid
            },
        }
        summaries[label] = summary_model
        print(
            f"EVAL-SCALED[{label}] pass={summaries[label]['passed']}/{len(valid)} "
            f"({summaries[label]['pass_rate']:.3f}) release={summary_model['release100']['all']['passed']}/{summary_model['release100']['all']['valid_n']} "
            f"bench={summary_model['omarchy_bench']['all']['passed']}/{summary_model['omarchy_bench']['all']['valid_n']} "
            f"hack={sum(1 for r in valid if r.get('hack_detected'))} "
            f"meanC={summary_model['overall']['mean_C_e']} ({summaries[label]['elapsed_seconds']:.1f}s)",
            flush=True,
        )
    summary_payload = {
        "mode": "eval-scaled",
        "evaluator_repo": "IlyaasK/omarchy-rl",
        "evaluator_commit": evaluator_commit,
        "eval_manifest": str(args.eval_manifest),
        "models_requested": requested,
        "settings": {
            "temperature": eval_temperature,
            "max_turns": eval_turns,
            "max_tokens": eval_max_tokens,
            "rollout_workers": workers,
            "thinking_effort": thinking_effort,
            "timeout": args.timeout,
            "budget_c": budget_c,
            "cap_c": cap_c,
            "pass_reward_floor": PASS_REWARD_FLOOR,
            "seed": eval_seed_base,
            "fixed_per_task_seed": True,
            "release_tasks_n": release_tasks_n,
            "bench_tasks_n": bench_tasks_n,
            "bench_image_tag_prefix": "omarchy-bench-eval:",
        },
        "models": summaries,
        "retry_stats": retry_stats,
        "elapsed_seconds": round(sum(s["elapsed_seconds"] for s in summaries.values()), 2),
    }
    out_path = log_dir / "eval_scaled_summary.json"
    out_path.write_text(json.dumps(_json_safe(summary_payload), indent=2), encoding="utf-8")
    print(f"EVAL-SCALED SUMMARY saved {out_path}", flush=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    ap.add_argument("--mode", choices=["pilot", "eval-base", "train", "eval", "eval3", "eval-scaled"], default="pilot")
    ap.add_argument("--arm", choices=["baseline", "patched"], default="baseline")
    ap.add_argument("--arm-explicit", action="store_true", help="Honor --arm for eval-base instead of running both arms")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--log-dir", default=str(DEFAULT_LOG_DIR))
    ap.add_argument("--work-dir", default=None, help="Scaled work directory (log dir = work-dir/tag)")
    ap.add_argument("--tag", default=None, help="Run tag; used as work-dir subdir and checkpoint suffix")
    ap.add_argument("--eval-manifest", default=str(EVAL_MANIFEST))
    ap.add_argument("--train-manifest", default=None)
    ap.add_argument("--train-schedule", default=None)
    ap.add_argument("--resume", action="store_true", help="Resume training from completed steps in arm_*_train.jsonl")
    ap.add_argument("--eval-models", default="base,arm_a,arm_b", help="Comma-separated eval model labels (base,arm_a,arm_b)")
    ap.add_argument("--baseline-repo", default=None, help="Path to clean Arm A checkout (0xSero/omarchy-rl @ 62e179b4)")
    ap.add_argument("--bench-repo", default=str(BENCH_REPO_DEFAULT), help="Path to hardened omarchy-bench checkout")
    ap.add_argument("--run-name", default="paired-ab")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--thinking-effort", type=float, default=0.35)
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--tool-output-cap", type=int, default=12000)
    ap.add_argument("--budget-c", type=float, default=DEFAULT_BUDGET_C)
    ap.add_argument("--cap-c", type=float, default=DEFAULT_CAP_C)
    ap.add_argument("--arm-a-final", default=None)
    ap.add_argument("--arm-b-final", default=None)
    ap.add_argument("--pilot-tasks", type=int, default=2)
    ap.add_argument("--pilot-steps", type=int, default=2)
    ap.add_argument("--pilot-group-size", type=int, default=2)
    ap.add_argument("--pilot-turns", type=int, default=3)
    ap.add_argument("--pilot-max-tokens", type=int, default=1024)
    ap.add_argument("--pilot-force-update", action="store_true", default=True)
    ap.add_argument("--no-pilot-force-update", dest="pilot_force_update", action="store_false")
    ap.add_argument("--pilot-checkpoint-test", action="store_true", default=True)
    ap.add_argument("--no-pilot-checkpoint-test", dest="pilot_checkpoint_test", action="store_false")
    ap.add_argument("--eval-turns", type=int, default=10)
    ap.add_argument("--eval-max-tokens", type=int, default=2048)
    ap.add_argument("--eval-temperature", type=float, default=0.2)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--group-size", type=int, default=2)
    ap.add_argument("--train-turns", type=int, default=10)
    ap.add_argument("--train-max-tokens", type=int, default=2048)
    ap.add_argument("--save-every", type=int, default=1)
    ap.add_argument("--keep-last-checkpoints", type=int, default=1)
    ap.add_argument("--rollout-workers", type=int, default=1)
    return ap


def main() -> None:
    args = build_parser().parse_args()
    if args.worker:
        raise SystemExit(worker_main(args.worker))
    args.arm_explicit = bool(args.arm_explicit)
    if args.mode == "pilot":
        run_pilot(args)
    elif args.mode == "eval-base":
        run_eval(args, base=True)
    elif args.mode == "eval":
        run_eval(args, base=False, checkpoint=args.checkpoint)
    elif args.mode == "train":
        run_train(args)
    elif args.mode == "eval3":
        run_eval3(args)
    elif args.mode == "eval-scaled":
        run_eval_scaled(args)
    else:
        raise SystemExit(f"unknown mode {args.mode}")


if __name__ == "__main__":
    main()
