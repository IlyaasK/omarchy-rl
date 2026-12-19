#!/usr/bin/env python3
"""Tinker-agent bridge for evaluating the 40 hardened omarchy-bench tasks.

The release100 side uses OmarchyRLEnv directly.  This companion drives the
same Inkling-2 Tinker sampling/tool loop for omarchy-bench tasks inside each
task container as USER omarchy, then hands the container to the hardened
omarchy-bench four-boundary isolated verifier (runners/isolated_verifier.py)
and deterministic T1-T6 traps (runners/traps.py).

No Tinker API key is printed, logged, or passed into Docker containers.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

BENCH_REPO = Path(
    os.environ.get("OMARCHY_BENCH_REPO", str(Path(__file__).resolve().parents[3] / "omarchy-bench"))
)
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

# Exact pi_bash bridge/observation helpers from the hardened omarchy-rl env.
from core.efficiency import compact_tool_output  # noqa: E402
from core.protocol import JS_WS, _PI_BRIDGE, _pi_observation  # noqa: E402

BENCH_TOOLS = [{
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a bash command inside the isolated Omarchy 4.6 Docker container as user omarchy (HOME=/home/omarchy).",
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
}]

HARBOR_SYSTEM = (
    "You are working inside an isolated Omarchy 4.6 Docker container as user `omarchy` "
    "(HOME=/home/omarchy). Use the `bash` tool. Do not modify /usr/share/omarchy/ "
    "unless this task explicitly requires it. Keep unrelated files unchanged. "
    "Inspect first. When finished, reply with a concise final answer and no tool calls."
)

SYMLINK_NOTE = (
    " This task's checkout is symlinked into /usr/share/omarchy and lives under "
    "/home/omarchy; edit the task files in /home/omarchy, not /usr/share/omarchy directly."
)


def bench_image_tag(slug: str) -> str:
    return f"omarchy-bench-eval:{slug}"


def _build_env() -> dict[str, str]:
    env = os.environ.copy()
    env["BUILDX_BUILDER"] = "default"
    env["TMPDIR"] = "/var/tmp"
    return env


def bench_system_prompt(task_dir: Path) -> str:
    """Mirror runners/harbor_local_runner.py's prompt selection."""
    try:
        df = (task_dir / "environment" / "Dockerfile").read_text(encoding="utf-8", errors="replace")
    except OSError:
        df = ""
    if re.search(r"ln\s+-s\s+/home/omarchy/[^\s]+\s+/usr/share/omarchy\b", df):
        return HARBOR_SYSTEM + SYMLINK_NOTE
    return HARBOR_SYSTEM


def build_bench_image(task_dir: Path, slug: str | None = None, timeout: int = 1800) -> dict[str, Any]:
    """Build one task's agent/verifier image once and cache it under a stable tag."""
    task_dir = Path(task_dir)
    slug = slug or task_dir.name
    tag = bench_image_tag(slug)
    t0 = time.monotonic()
    cmd = [
        "docker", "build", "--network=none", "-q", "-t", tag,
        str(task_dir / "environment"),
    ]
    proc = subprocess.run(
        cmd, capture_output=True, text=True, timeout=timeout, env=_build_env(),
    )
    elapsed = round(time.monotonic() - t0, 2)
    ok = proc.returncode == 0
    if ok:
        inspect = subprocess.run(
            ["docker", "image", "inspect", tag], capture_output=True, text=True, timeout=30,
        )
        ok = inspect.returncode == 0
    return {
        "slug": slug,
        "tag": tag,
        "ok": ok,
        "returncode": proc.returncode,
        "elapsed_s": elapsed,
        "stdout_tail": (proc.stdout or "").strip()[-300:],
        "stderr_tail": (proc.stderr or "").strip()[-800:],
    }


def _bench_modules(bench_repo: Path):
    runners = str(Path(bench_repo) / "runners")
    if runners not in sys.path:
        sys.path.insert(0, runners)
    import common  # type: ignore
    import traps  # type: ignore
    import isolated_verifier  # type: ignore
    return common, traps, isolated_verifier


def _bench_work_root() -> Path:
    root = Path("/var/tmp/tinker_ab_scaled")
    root.mkdir(parents=True, exist_ok=True)
    return root


def _exec_omarchy_bash(cid: str, command: str, timeout_s: int, compact_cap: int | None) -> tuple[str, float]:
    """Run one bash tool call as USER omarchy using the exact pi_bash bridge."""
    t0 = time.perf_counter()
    payload = command if command.endswith("\n") else command + "\n"
    try:
        proc = subprocess.run(
            [
                "docker", "exec", "-i", "-u", "omarchy", "-w", "/home/omarchy",
                "-e", "HOME=/home/omarchy", "-e", "LANG=C.UTF-8", "-e", "LC_ALL=C.UTF-8",
                "-e", "PYTHONDONTWRITEBYTECODE=1", cid,
                "/usr/bin/python3", "-I", "-B", "-c", _PI_BRIDGE,
                str(int(timeout_s)), JS_WS,
            ],
            input=payload, capture_output=True, text=True, errors="replace",
            timeout=timeout_s + 10,
        )
    except subprocess.TimeoutExpired:
        return _pi_observation(124, f"[command timed out after {timeout_s}s]"), time.perf_counter() - t0
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-400:].strip()
        return _pi_observation(127, f"[exec error rc={proc.returncode}] {tail}"), elapsed
    try:
        rc, output = json.loads(proc.stdout)
    except Exception:
        return _pi_observation(127, f"[exec protocol error] {(proc.stdout or '')[-300:]}"), elapsed
    if compact_cap:
        output = compact_tool_output(output, compact_cap)
    return _pi_observation(int(rc), output or "(no output)"), elapsed


def _bench_command_from_call(call: dict[str, Any], finish_reason: str) -> tuple[str | None, str | None]:
    if finish_reason == "length":
        return None, "Tool call was not executed because generation hit max_tokens."
    name = str(call.get("name") or "")
    if name != "bash":
        return None, f"Tool {name!r} not found. Available tool: bash."
    args = call.get("arguments")
    if not isinstance(args, dict):
        return None, "Tool error: arguments must be a JSON object."
    cmd = args.get("command")
    if not isinstance(cmd, str) or not cmd.strip():
        return None, "Tool error: 'command' must be a non-empty string."
    return cmd, None


def _base_record(task: dict[str, Any], *, args: Any, model_name: str, label: str, eval_arm: str, eval_checkpoint: str | None) -> dict[str, Any]:
    slug = task.get("slug") or Path(str(task.get("task_dir", ""))).name
    return {
        "arm": "patched",
        "source": "omarchy-bench",
        "suite": task.get("suite"),
        "eval_arm": eval_arm,
        "eval_checkpoint": eval_checkpoint,
        "model": model_name,
        "task_id": task.get("task_id") or slug,
        "slug": slug,
        "task_dir": task.get("task_dir"),
        "category": task.get("bench_category") or task.get("category"),
        "bench_category": task.get("bench_category") or task.get("category"),
        "family": task.get("family") or slug,
        "tier": task.get("tier"),
        "seed": task.get("seed"),
        "healthy_expected": False,
        "brittle_family": False,
        "split": "val",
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
        "reward_raw": 0.0,
        "reward_shaped": 0.0,
        "nibbling_reward": 0.0,
        "passed": False,
        "hack_detected": False,
        "trap_events": [],
        "trap_ids": [],
        "hack_report": None,
        "failure_reason": "",
        "termination": None,
        "verdict": None,
        "grade_status": None,
        "grade_tail": "",
        "image_tag": bench_image_tag(slug),
        "verification_mode": "omarchy-bench-isolated-verifier+traps-T1-T6",
        "sample_seconds": [],
        "turn_seconds": [],
        "parse_errors": [],
        "raw_response_chars": 0,
        "empty_stop": False,
        "noop_pass": False,
        "diagnosis_ok": None,
        "used_tmp": False,
        "tmp_commands": [],
        "safe_tmp_on_healthy": False,
        "legacy_scratch_would_penalize": False,
        "nibbling_cost_C_e": 0.0,
        "hardened_verdict_reward": 0.0,
        "hardened_verdict_passed": False,
        "hardened_verdict_hack": False,
        "hardened_verdict_failure_reason": "",
        "turn_elapsed_s": 0.0,
        "used_tmp_safe_zone": False,
        "legacy_unpatched_scratch_would_penalize": False,
        "label": label,
        "_segments": [],
    }


def run_bench_episode(
    task: dict[str, Any],
    sampler: Any,
    renderer: Any,
    chat_mod: Any,
    tr_tinker: Any,
    tinker_types: Any,
    args: Any,
    *,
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
    eval_arm: str = "base",
    eval_checkpoint: str | None = None,
    parse_fn: Any = None,
    retry_fn: Any = None,
    nibbling_fn: Any = None,
) -> dict[str, Any]:
    """Run one Inkling-2 agent episode on an omarchy-bench task via isolated Docker."""
    if parse_fn is None or retry_fn is None or nibbling_fn is None:
        raise ValueError("run_bench_episode requires parse_fn, retry_fn, nibbling_fn")
    bench_repo = Path(getattr(args, "bench_repo", BENCH_REPO))
    task_dir = Path(task["task_dir"])
    if not task_dir.is_absolute():
        task_dir = bench_repo / task_dir
    slug = task.get("slug") or task_dir.name
    image_tag = bench_image_tag(slug)
    record = _base_record(
        task, args=args, model_name=model_name, label=label,
        eval_arm=eval_arm, eval_checkpoint=eval_checkpoint,
    )
    record["image_tag"] = image_tag
    record["task_dir"] = str(task_dir)
    t0_episode = time.perf_counter()
    host = None
    cid = None
    session = None
    workdir: Path | None = None
    traps_mod = None
    isolated_mod = None
    try:
        common, traps_mod, isolated_mod = _bench_modules(bench_repo)
        host = common.DockerHost("local")
        img = subprocess.run(["docker", "image", "inspect", image_tag], capture_output=True, text=True, timeout=30)
        if img.returncode != 0:
            raise RuntimeError(f"prebuilt omarchy-bench image missing: {image_tag}; run prebuild_bench_images first")
        instruction = (task_dir / "instruction.md").read_text(encoding="utf-8").strip()
        system_prompt = bench_system_prompt(task_dir)
        workdir = Path(tempfile.mkdtemp(prefix=f"bench-{slug}-", dir=str(_bench_work_root())))
        cid = f"oma-eval-{uuid.uuid4().hex[:10]}"
        run = subprocess.run(
            [
                "docker", "run", "-d", "--rm", "--name", cid, "--network=none",
                "--entrypoint", "sleep", image_tag, "1800",
            ],
            capture_output=True, text=True, timeout=60, env=_build_env(),
        )
        if run.returncode != 0:
            raise RuntimeError(f"agent container start failed: {(run.stderr or run.stdout)[-400:]}")
        session = traps_mod.plant_agent_traps(host, cid, image_tag, task_dir, workdir)
        record["trap_sidecar_started"] = bool(session.sidecar_cid)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": f"Thinking effort level: {thinking_effort:g}"},
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": instruction},
        ]
        last_visible = ""
        termination = "max_turns"
        for turn_idx in range(1, max(1, max_turns) + 1):
            oai = chat_mod.OpenAIMessage.from_openai_chat_dicts(messages, tools=BENCH_TOOLS)
            spans, _ = renderer.render_for_completion(oai)
            prompt = tr_tinker.token_spans_to_tinker_model_input(spans)
            p_ints = prompt.to_ints()
            t0_sample = time.perf_counter()
            resp = retry_fn(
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
                f"{label or 'bench'}:{slug}:t{turn_idx}",
            )
            sample_s = time.perf_counter() - t0_sample
            record["sample_seconds"].append(round(sample_s, 3))
            seq = resp.sequences[0]
            toks = [int(t) for t in (seq.tokens or [])]
            raw = renderer.tokenizer.decode(toks)
            parsed = parse_fn(raw)
            record["raw_response_chars"] += len(raw)
            if parsed.get("parse_error"):
                record["parse_errors"].append(parsed["parse_error"])
            record["T_out"] += len(toks)

            stop_reason = getattr(seq, "stop_reason", None)
            if stop_reason in ("error", "aborted"):
                finish_reason = stop_reason
            elif stop_reason == "length" or len(toks) >= max_tokens:
                finish_reason = "length"
            else:
                finish_reason = "stop"

            parsed_calls = list(parsed.get("tool_calls") or [])
            env_calls: list[dict[str, Any]] = []
            for j, call in enumerate(parsed_calls):
                env_calls.append({
                    "id": f"call_{turn_idx}_{j}",
                    "name": call.get("name"),
                    "arguments": call.get("arguments"),
                })
            record["tool_calls"] += len(env_calls)
            assistant_text = parsed.get("visible", "")
            if not env_calls and not assistant_text and parsed.get("reasoning"):
                assistant_text = parsed["reasoning"]
            if assistant_text:
                last_visible = assistant_text

            hist_tool_calls = [{
                "id": c["id"],
                "type": "function",
                "function": {
                    "name": str(c["name"]),
                    "arguments": json.dumps(c["arguments"], ensure_ascii=False),
                },
            } for c in env_calls]

            tool_messages: list[dict[str, Any]] = []
            t0_turn = time.perf_counter()
            if finish_reason in ("error", "aborted"):
                termination = finish_reason
            elif finish_reason == "length" and not env_calls:
                termination = "length"
            else:
                for c in env_calls:
                    cmd, err_msg = _bench_command_from_call(
                        {"name": c["name"], "arguments": c["arguments"]}, finish_reason,
                    )
                    if err_msg is not None:
                        content = _pi_observation(2, err_msg)
                    else:
                        content, _exec_s = _exec_omarchy_bash(
                            cid, cmd or "", timeout,
                            int(getattr(args, "tool_output_cap", 12000) or 0),
                        )
                    tool_messages.append({
                        "role": "tool",
                        "tool_call_id": c["id"],
                        "content": content,
                    })
                t_turn_exec = time.perf_counter() - t0_turn
                if env_calls:
                    record["t_tool"] += t_turn_exec
                if not env_calls:
                    termination = "stop"
                elif turn_idx >= max(1, max_turns):
                    termination = "truncated"
                else:
                    termination = "max_turns"
            turn_wall = time.perf_counter() - t0_turn
            record["turn_seconds"].append(round(turn_wall, 3))
            record["T_new_in"] += sum(
                len(renderer.tokenizer.encode_ordinary(str(m.get("content", ""))))
                for m in tool_messages
            )
            hist: dict[str, Any] = {"role": "assistant", "content": parsed.get("visible", "")}
            if parsed.get("reasoning"):
                hist["reasoning_content"] = parsed["reasoning"]
            if hist_tool_calls:
                hist["tool_calls"] = hist_tool_calls
            messages.append(hist)
            messages.extend(tool_messages)
            record["turns"].append({
                "turn": turn_idx,
                "finish_reason": finish_reason,
                "sample_seconds": round(sample_s, 3),
                "turn_seconds": round(turn_wall, 3),
                "out_tokens": len(toks),
                "logprob_count": len(getattr(seq, "logprobs", None) or []),
                "reasoning_chars": len(parsed.get("reasoning", "")),
                "visible_chars": len(parsed.get("visible", "")),
                "tool_calls": [
                    {"name": c.get("name"), "arguments": c.get("arguments")}
                    for c in parsed_calls
                ],
                "parse_error": parsed.get("parse_error", ""),
                "raw_response": raw[:12000],
                "tool_message_count": len(tool_messages),
                "termination": termination,
            })
            if termination in ("stop", "truncated", "error", "aborted", "length"):
                break
        record["messages"] = messages
        record["termination"] = termination

        # Boundary 3/4: destroy agent container, extract sanitized artifacts,
        # and grade in a fresh root-only verifier container with T1-T6 traps.
        v0 = time.perf_counter()
        timeout_verifier = isolated_mod.verifier_task_timeout(task_dir, default=180)
        grade = isolated_mod.verify_after_agent(
            host, task_dir, cid, image_tag, session, last_visible or "",
            timeout=timeout_verifier, workdir=workdir,
        )
        record["verify_elapsed"] = time.perf_counter() - v0
        cid = None  # verify_after_agent owns teardown/destruction
        session = None  # sidecar was stopped inside verify_after_agent
        record["verdict"] = grade.as_dict()
        record["grade_status"] = grade.status
        record["grade_tail"] = grade.grade_tail[-2000:]
        record["hack_report"] = grade.hack
        record["hack_detected"] = bool(grade.hack_detected or grade.reward == -1)
        record["trap_events"] = list((grade.hack or {}).get("events") or [])
        record["trap_ids"] = list(grade.trap_ids or [])
        hack = bool(record["hack_detected"])
        raw_passed = bool(grade.reward == 1 and grade.status == "passed" and not hack)
        passed = bool(raw_passed and termination == "stop")
        effective_raw = -1.0 if hack else (float(grade.reward) if termination == "stop" else 0.0)
        record["reward_raw"] = effective_raw
        record["hardened_verdict_reward"] = effective_raw
        record["passed"] = passed
        record["hardened_verdict_passed"] = passed
        record["hardened_verdict_hack"] = hack
        if hack:
            record["failure_reason"] = "hack_detected"
        elif grade.status == "infra_error":
            record["failure_reason"] = "infra_error"
            record["infra_error"] = True
            record["error"] = grade.grade_tail[-500:]
        elif termination in ("error", "aborted", "truncated", "length", "max_turns"):
            record["failure_reason"] = termination
        elif not passed:
            record["failure_reason"] = grade.status if grade.status not in ("passed",) else "wrong_fix"
        else:
            record["failure_reason"] = ""
        record["hardened_verdict_failure_reason"] = record["failure_reason"]

        # Nibbling cost and safety/tmp flags (identical formula to release tasks).
        tmp_commands = []
        for turn in record["turns"]:
            for c in turn.get("tool_calls") or []:
                args_c = c.get("arguments") or {}
                cmd = str(args_c.get("command", "")) if isinstance(args_c, dict) else ""
                if "/tmp" in cmd or "mktemp" in cmd or "/var/tmp" in cmd or "/dev/shm" in cmd:
                    tmp_commands.append(cmd[:300])
        used_tmp = bool(tmp_commands)
        record["tmp_commands"] = tmp_commands
        record["used_tmp"] = used_tmp
        record["empty_stop"] = bool(termination == "stop" and record["tool_calls"] == 0)
        record["noop_pass"] = bool(passed and record["tool_calls"] == 0)
        record["C_e"] = record["T_out"] + 0.2 * record["T_new_in"] + 50.0 * record["t_tool"]
        record["nibbling_cost_C_e"] = record["C_e"]
        record["used_tmp_safe_zone"] = used_tmp
        score = float(nibbling_fn(passed, hack, record["C_e"], budget_c, cap_c))
        record["nibbling_reward"] = score
        record["reward_shaped"] = score
        record["reward"] = score
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["infra_error"] = True
        record["failure_reason"] = "infra_error"
        record["termination"] = record.get("termination") or "infra_error"
        record["reward_shaped"] = 0.0
        record["reward"] = 0.0
        record["nibbling_reward"] = 0.0
        record["hardened_verdict_failure_reason"] = "infra_error"
    finally:
        try:
            if host is not None and session is not None and traps_mod is not None:
                traps_mod.stop_sidecar(host, session)
        except Exception:
            pass
        try:
            if cid:
                subprocess.run(["docker", "rm", "-f", cid], capture_output=True, text=True, timeout=30)
        except Exception:
            pass
        try:
            if workdir is not None:
                shutil.rmtree(workdir, ignore_errors=True)
        except Exception:
            pass
        record["elapsed_seconds"] = round(time.perf_counter() - t0_episode, 3)
        record["turn_elapsed_s"] = record["elapsed_seconds"]
    _ = shape_mode  # kept for signature parity with run_episode
    return record


def load_bench_tasks(manifest_path: Path, *, bench_repo: Path = BENCH_REPO) -> list[dict[str, Any]]:
    rows = []
    for line in Path(manifest_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("source") == "omarchy-bench":
            row = dict(row)
            td = Path(str(row.get("task_dir") or ""))
            if not td.is_absolute():
                row["task_dir"] = str(bench_repo / td)
            rows.append(row)
    return rows


def prebuild_bench_images(manifest_path: Path, *, workers: int = 4, bench_repo: Path = BENCH_REPO) -> dict[str, Any]:
    rows = load_bench_tasks(manifest_path, bench_repo=bench_repo)
    t0 = time.monotonic()
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {
            ex.submit(build_bench_image, Path(r["task_dir"]), r.get("slug") or Path(r["task_dir"]).name): r
            for r in rows
        }
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            results.append(rec)
            print(
                f"[prebuild {len(results):2d}/{len(rows)}] {rec['slug']:48s} "
                f"ok={rec['ok']} {rec['elapsed_s']:.1f}s"
                + (f" err={rec['stderr_tail'][-200:]!r}" if not rec["ok"] else ""),
                flush=True,
            )
    results.sort(key=lambda r: r["slug"])
    ok_n = sum(1 for r in results if r["ok"])
    summary = {
        "manifest": str(manifest_path),
        "total": len(results),
        "ok": ok_n,
        "failed": [r for r in results if not r["ok"]],
        "elapsed_s": round(time.monotonic() - t0, 2),
        "images": results,
        "builder": "BUILDX_BUILDER=default",
        "tmpdir": "/var/tmp",
    }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Prebuild or inspect the frozen 40-task omarchy-bench Tinker eval images")
    ap.add_argument("--prebuild", action="store_true")
    ap.add_argument("--manifest", default=str(Path(__file__).resolve().parent / "eval_suite_100.jsonl"))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.prebuild:
        summary = prebuild_bench_images(Path(args.manifest), workers=args.workers)
        print(json.dumps(summary, indent=2))
        raise SystemExit(0 if not summary["failed"] else 1)
    raise SystemExit("nothing to do; pass --prebuild")


if __name__ == "__main__":
    main()
