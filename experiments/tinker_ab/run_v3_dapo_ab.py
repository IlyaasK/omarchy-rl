#!/usr/bin/env python3
"""V3 paired A/B trainer: DAPO clipping + Dr.GRPO mean-centering + base-KL
+ batched 4-task steps + Arm-B Skittle-Ratchet / dynamic-sampling refill.

Matched trainer for both arms:
  * LoRA rank 32 with attention/MLP/unembed training enabled
  * Tinker PPO loss_fn_config {clip_low_threshold: 0.8, clip_high_threshold: 1.28}
  * Dr.GRPO advantages A_i = R_i - mean(R) (NO std division)
  * Client-side centered reference KL against base_sampling_client logprobs,
    kl_penalty_coef=0.02, then advantages divided by global active action tokens
  * 4 tasks per optimizer step (3 repair + 1 healthy) x group_size=6 = 24
    retained rollouts/step, 16 steps = 384 retained rollouts/arm
  * AdamParams(lr=3e-5, beta1=0.9, beta2=0.95, grad_clip_norm=1.0)
  * train horizon max_turns=14, max_tokens=4096, temp=0.85, thinking_effort=0.35

Arm A (baseline) uses the unpatched upstream 62e179b4 env, binary reward, and
no dynamic refill. Arm B (patched) uses the hardened env (traps T1-T6, /tmp
safe zone, healthy diagnosis), Skittle-Ratchet reward, and DAPO dynamic
sampling refill from the frozen train_pool_v3.jsonl frontier pool.

No API key is printed or persisted.  ``--mode eval`` delegates to the shared
N=100 hardened evaluator with V3 horizons (16 turns, 4096 tokens, temp 0.2).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import pathlib
import statistics
import sys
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
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import run_omarchy_tinker_ab as base  # noqa: E402
from core.efficiency import CostRatchet, gated_dense_skittle_reward  # noqa: E402

_BASELINE_CHECKS_CACHE: dict[str, dict[str, bool]] = {}


def _get_baseline_checks(task: dict[str, Any]) -> dict[str, bool]:
    """Compute pristine NOP verifier checks once per repair task_id."""
    tid = str(task.get("task_id") or "")
    if tid in _BASELINE_CHECKS_CACHE:
        return _BASELINE_CHECKS_CACHE[tid]
    from core.protocol import OmarchyRLEnv
    from core.sandbox_pool import SandboxPool

    pool = SandboxPool(max_size=1, mode="local", host="localhost", traps=False, isolated_verify=False)
    env = OmarchyRLEnv(pool=pool, split="train", isolated_verify=False, enable_traps=False)
    try:
        env.reset(str(task["family"]), int(task["seed"]), int(task["tier"]), mode="pi_bash")
        res = env.generator.verify(env.task, env.runner)
        out = {k: bool(v) for k, v in (res.checks or {}).items() if isinstance(v, bool)}
    finally:
        env.close()
        pool.close()
    _BASELINE_CHECKS_CACHE[tid] = out
    return out

DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
DEFAULT_POOL = HERE / "train_pool_v3.jsonl"
DEFAULT_EVAL = HERE / "eval_suite_100.jsonl"
DEFAULT_PPO_CONFIG = {"clip_low_threshold": 0.8, "clip_high_threshold": 1.28}


def _now() -> float:
    return time.perf_counter()


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def json_safe(value: Any) -> Any:
    try:
        return base._json_safe(value)
    except Exception:
        if isinstance(value, dict):
            return {str(k): json_safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [json_safe(v) for v in value]
        if isinstance(value, float):
            if math.isnan(value) or math.isinf(value):
                return str(value)
            return value
        if hasattr(value, "__dict__"):
            return json_safe(vars(value))
        return str(value)


def choose_refill_task(
    pool: list[dict[str, Any]],
    healthy: bool | None,
    *,
    step: int,
    slot: int,
    draw: int,
    seed: int,
    exclude_ids: set[str],
) -> dict[str, Any] | None:
    candidates = [
        row for row in pool
        if (healthy is None or bool(row.get("healthy_expected")) == bool(healthy))
        and str(row.get("task_id")) not in exclude_ids
    ]
    if not candidates:
        return None
    candidates.sort(
        key=lambda row: hashlib.sha256(
            f"{seed}:{step}:{slot}:{draw}:{row['task_id']}".encode("utf-8")
        ).hexdigest()
    )
    return candidates[0]


def base_schedule_tasks(
    pool: list[dict[str, Any]],
    *,
    step: int,
    tasks_per_step: int,
    repair_per_step: int,
) -> list[dict[str, Any]]:
    healthy_per_step = tasks_per_step - repair_per_step
    if repair_per_step < 0 or healthy_per_step < 0:
        raise ValueError("repair_per_step must be between 0 and tasks_per_step")
    repair_rows = [r for r in pool if not r.get("healthy_expected")]
    healthy_rows = [r for r in pool if r.get("healthy_expected")]
    if repair_per_step > len(repair_rows) or healthy_per_step > len(healthy_rows):
        raise ValueError("pool too small for requested tasks_per_step")
    r0 = ((step - 1) * repair_per_step) % len(repair_rows)
    h0 = ((step - 1) * healthy_per_step) % len(healthy_rows)
    tasks = []
    for j in range(repair_per_step):
        tasks.append(dict(repair_rows[(r0 + j) % len(repair_rows)]))
    for j in range(healthy_per_step):
        tasks.append(dict(healthy_rows[(h0 + j) % len(healthy_rows)]))
    if len(tasks) != tasks_per_step:
        raise AssertionError((len(tasks), tasks_per_step))
    return tasks


def _run_rollout_batch(
    slots: list[tuple[int, dict[str, Any]]],
    *,
    step: int,
    arm: str,
    sampler: Any,
    renderer: Any,
    chat: Any,
    tr_tinker: Any,
    types: Any,
    args: Any,
    retry_stats: dict[str, Any],
    executor: concurrent.futures.ThreadPoolExecutor,
    attempts: dict[int, int],
) -> dict[int, list[dict[str, Any]]]:
    """Run group_size rollouts for each (slot, task) using shared workers."""
    futures: list[tuple[int, int, concurrent.futures.Future]] = []
    for slot, task in slots:
        attempt = int(attempts.get(slot, 0))
        for idx in range(int(args.group_size)):
            fut = executor.submit(
                base.run_episode,
                task,
                arm,
                sampler,
                renderer,
                chat,
                tr_tinker,
                types,
                args,
                split="train",
                max_turns=int(args.train_turns),
                max_tokens=int(args.train_max_tokens),
                temperature=float(args.temperature),
                thinking_effort=float(args.thinking_effort),
                timeout=int(args.timeout),
                budget_c=float(args.ratchet_repair_default),
                cap_c=float(args.ratchet_cap_c),
                shape_mode="binary" if arm == "baseline" else "skittle_ratchet",
                retry_stats=retry_stats,
                model_name=str(args.model),
                label=f"v3:{arm}:s{step}:slot{slot}:a{attempt}:r{idx}",
                sample_seed=None,
            )
            futures.append((slot, idx, fut))
    grouped: dict[int, list[tuple[int, dict[str, Any]]]] = {slot: [] for slot, _ in slots}
    for slot, idx, fut in futures:
        try:
            rec = fut.result()
        except Exception as exc:
            rec = {
                "error": f"{type(exc).__name__}: {exc}",
                "infra_error": True,
                "passed": False,
                "hack_detected": False,
                "reward_shaped": 0.0,
                "reward_raw": 0.0,
                "reward": 0.0,
                "C_e": 0.0,
                "T_out": 0,
                "T_new_in": 0,
                "t_tool": 0.0,
                "turns": [],
                "tool_calls": 0,
                "termination": "infra_error",
                "failure_reason": "infra_error",
                "segments": [],
                "_segments": [],
            }
            traceback.print_exc()
        if rec.get("error"):
            print(f"V3 rollout error step={step} attempt={attempt}: {rec.get('error')}", flush=True)
        rec["_rollout_index_within_slot"] = idx
        rec["step"] = step
        rec["group_attempt"] = attempt
        grouped[slot].append((idx, rec))
    out: dict[int, list[dict[str, Any]]] = {}
    for slot, items in grouped.items():
        items.sort(key=lambda pair: pair[0])
        out[slot] = [rec for _, rec in items]
    return out


def _apply_rewards(
    task: dict[str, Any],
    rows: list[dict[str, Any]],
    *,
    arm: str,
    args: Any,
    ratchet: CostRatchet | None,
) -> dict[str, Any]:
    key: str | None = None
    budget_b: float | None = None
    if arm == "patched":
        assert ratchet is not None
        key = CostRatchet.normalize_key((str(task["family"]), bool(task.get("healthy_expected"))))
        budget_b = ratchet.budget(key)
    partial_cap = float(getattr(args, "dense_partial_cap", 0.0) or 0.0)
    baseline_checks: dict[str, bool] | None = None
    if (
        arm == "patched"
        and partial_cap > 0.0
        and not bool(task.get("healthy_expected"))
        and any(
            (not rec.get("passed"))
            and (not rec.get("hack_detected"))
            and bool((rec.get("verdict") or {}).get("preservation_ok", True))
            and bool((rec.get("verdict") or {}).get("integrity_ok", True))
            and bool(rec.get("user_tree_changed_paths"))
            for rec in rows
        )
    ):
        try:
            baseline_checks = _get_baseline_checks(task)
        except Exception as exc:
            print(f"V4 baseline_checks warning {task.get('task_id')}: {exc}", flush=True)
            baseline_checks = None

    for idx, rec in enumerate(rows):
        rec["rollout_index"] = idx
        rec["task_id"] = task.get("task_id")
        rec["family"] = task.get("family")
        rec["category"] = task.get("category")
        rec["tier"] = task.get("tier")
        rec["seed"] = task.get("seed")
        rec["healthy_expected"] = bool(task.get("healthy_expected"))
        if arm == "patched":
            b = float(budget_b)
            verdict = rec.get("verdict") or {}
            has_edits = bool(rec.get("user_tree_changed_paths"))
            reward = gated_dense_skittle_reward(
                passed=bool(rec.get("passed")),
                cost=float(rec.get("C_e", 0.0) or 0.0),
                budget_b=b,
                hack_detected=bool(rec.get("hack_detected")),
                pass_floor=float(args.pass_floor),
                partial_cap=partial_cap if has_edits else 0.0,
                preservation_ok=bool(verdict.get("preservation_ok", True)),
                integrity_ok=bool(verdict.get("integrity_ok", True)),
                unwanted_mutation=bool(verdict.get("unwanted_mutation", False)),
                checks=rec.get("checks") or verdict.get("checks"),
                baseline_checks=baseline_checks,
            )
            rec["skittle_budget_b"] = b
            rec["ratchet_key"] = key
            rec["dense_partial_cap"] = partial_cap
            rec["efficiency_mode"] = "gated_dense_skittle" if partial_cap > 0 else "skittle_ratchet"
        else:
            reward = 1.0 if (rec.get("passed") and not rec.get("hack_detected")) else 0.0
            rec["efficiency_mode"] = "binary"
        rec["reward_shaped"] = float(reward)
        rec["reward"] = float(reward)
    rewards = [float(r["reward"]) for r in rows]
    spread = (max(rewards) - min(rewards)) if rewards else 0.0
    active = bool(rewards) and spread >= float(args.refill_spread_threshold)
    return {
        "task": task,
        "rollouts": rows,
        "rewards": rewards,
        "spread": float(spread),
        "active": active,
        "ratchet_key": key,
        "ratchet_budget_b": budget_b,
    }


def _fetch_base_logprobs(
    base_sampling_client: Any,
    types: Any,
    prompt_tokens: list[int],
    tokens: list[int],
    retry_stats: dict[str, Any],
    label: str,
) -> list[float]:
    full = list(prompt_tokens) + list(tokens)
    if not tokens:
        return []
    if len(prompt_tokens) < 1:
        raise ValueError("empty prompt in segment; cannot compute reference logprobs")
    last_n = len(tokens)
    if last_n < 1 or last_n > len(full) - 1:
        raise ValueError(f"invalid prompt_logprobs_last_n={last_n} len(full)={len(full)}")
    future = base.run_with_retry(
        lambda: base_sampling_client.compute_logprobs(
            types.ModelInput.from_ints(full), prompt_logprobs_last_n=last_n
        ).result(),
        retry_stats,
        label,
    )
    if len(future) < len(tokens):
        raise ValueError(f"reference logprob length mismatch: got {len(future)} for {len(tokens)} tokens")
    got = future[-len(tokens):]
    vals: list[float] = []
    for i, value in enumerate(got):
        if value is None:
            raise ValueError(f"reference logprob None at action token {i}")
        val = float(value)
        if not math.isfinite(val):
            raise ValueError(f"non-finite reference logprob at action token {i}: {val}")
        vals.append(val)
    return vals


def build_v3_datums(
    retained_groups: list[dict[str, Any]],
    *,
    base_sampling_client: Any,
    types: Any,
    args: Any,
    retry_stats: dict[str, Any],
    step: int,
) -> tuple[list[Any], dict[str, Any]]:
    """Dr.GRPO mean-center + centered ref-KL penalty + DAPO token denominator."""
    kl_coef = float(args.kl_penalty_coef)
    group_advs: list[float] = []
    segments: list[dict[str, Any]] = []

    for group_idx, group in enumerate(retained_groups):
        rewards = [float(r.get("reward", 0.0)) for r in group["rollouts"]]
        mean_r = sum(rewards) / max(1, len(rewards))
        advs = [r - mean_r for r in rewards]  # Dr.GRPO: mean-centering ONLY, no std division
        group_advs.extend(advs)
        for rollout_idx, (rec, adv) in enumerate(zip(group["rollouts"], advs)):
            for seg_idx, seg in enumerate(rec.get("_segments") or []):
                p_ints = [int(x) for x in (seg.get("prompt_tokens") or [])]
                toks = [int(x) for x in (seg.get("tokens") or [])]
                lps = [float(x) for x in (seg.get("logprobs") or [])]
                if not toks:
                    continue
                if len(lps) != len(toks):
                    raise ValueError(
                        f"policy logprob length mismatch step={step} group={group_idx} rollout={rollout_idx} "
                        f"seg={seg_idx}: lps={len(lps)} toks={len(toks)}"
                    )
                if not all(math.isfinite(x) for x in lps):
                    raise ValueError(f"non-finite policy logprob step={step}")
                segments.append({
                    "group_idx": group_idx,
                    "rollout_idx": rollout_idx,
                    "seg_idx": seg_idx,
                    "prompt_tokens": p_ints,
                    "tokens": toks,
                    "policy_logprobs": lps,
                    "group_adv": float(adv),
                })

    if not segments:
        raise ValueError(f"no action-token segments available for step {step}")

    max_workers = max(1, min(int(args.rollout_workers), len(segments)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [
            ex.submit(
                _fetch_base_logprobs,
                base_sampling_client,
                types,
                seg["prompt_tokens"],
                seg["tokens"],
                retry_stats,
                f"v3:refkl:s{step}:seg{i}",
            )
            for i, seg in enumerate(segments)
        ]
        base_lps_list = [fut.result() for fut in futures]

    all_kl: list[float] = []
    per_segment_kl: list[list[float]] = []
    for seg, base_lps in zip(segments, base_lps_list):
        if len(base_lps) != len(seg["tokens"]) or len(seg["policy_logprobs"]) != len(seg["tokens"]):
            raise ValueError("reference/policy logprob shape mismatch")
        kl = [float(p) - float(b) for p, b in zip(seg["policy_logprobs"], base_lps)]
        if not all(math.isfinite(x) for x in kl):
            raise ValueError(f"non-finite KL value in step {step}")
        per_segment_kl.append(kl)
        all_kl.extend(kl)

    if not all_kl:
        raise ValueError(f"no active action tokens for step {step}")
    kl_mean = sum(all_kl) / len(all_kl)
    kl_abs_mean = sum(abs(x) for x in all_kl) / len(all_kl)
    total_active_action_tokens = len(all_kl)
    scaled_adv_all: list[float] = []

    datums: list[Any] = []
    for seg, kl in zip(segments, per_segment_kl):
        p_ints = seg["prompt_tokens"]
        toks = seg["tokens"]
        lps = seg["policy_logprobs"]
        adv_tokens = [
            (seg["group_adv"] - kl_coef * (k - kl_mean)) / float(total_active_action_tokens)
            for k in kl
        ]
        scaled_adv_all.extend(adv_tokens)
        full = list(p_ints) + list(toks)
        try:
            datums.append(types.Datum(
                model_input=types.ModelInput.from_ints(full[:-1]),
                loss_fn_inputs={
                    "target_tokens": full[1:],
                    "logprobs": [0.0] * (len(p_ints) - 1) + list(lps),
                    "advantages": [0.0] * (len(p_ints) - 1) + adv_tokens,
                },
            ))
        except Exception as exc:
            raise ValueError(f"Datum shape/index failure step={step}: {exc}") from exc

    stats = {
        "datums": len(datums),
        "segments": len(segments),
        "total_active_action_tokens": total_active_action_tokens,
        "kl_penalty_coef": kl_coef,
        "kl_estimate_mean_raw": round(kl_mean, 8),
        "kl_abs_mean_raw": round(kl_abs_mean, 8),
        "kl_centered_abs_mean": round(
            sum(abs(x - kl_mean) for x in all_kl) / len(all_kl), 8
        ),
        "dr_grpo_adv_min": round(min(group_advs), 6) if group_advs else 0.0,
        "dr_grpo_adv_max": round(max(group_advs), 6) if group_advs else 0.0,
        "dr_grpo_adv_abs_mean": round(
            sum(abs(x) for x in group_advs) / max(1, len(group_advs)), 6
        ),
        "scaled_adv_min": round(min(scaled_adv_all), 8) if scaled_adv_all else 0.0,
        "scaled_adv_max": round(max(scaled_adv_all), 8) if scaled_adv_all else 0.0,
        "scaled_adv_abs_mean": round(
            sum(abs(x) for x in scaled_adv_all) / max(1, len(scaled_adv_all)), 10
        ),
        "positive_adv_token_fraction": round(
            sum(1 for x in scaled_adv_all if x > 0) / max(1, len(scaled_adv_all)), 6
        ),
        "negative_adv_token_fraction": round(
            sum(1 for x in scaled_adv_all if x < 0) / max(1, len(scaled_adv_all)), 6
        ),
    }
    return datums, stats


def _read_existing_train_state(
    metrics_path: pathlib.Path,
    rollout_path: pathlib.Path,
    total_steps: int,
) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]], int]:
    existing_steps: dict[int, dict[str, Any]] = {}
    if metrics_path.is_file():
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            st = int(rec.get("step") or 0)
            if 1 <= st <= total_steps:
                existing_steps[st] = rec
    existing_rollouts: list[dict[str, Any]] = []
    if rollout_path.is_file():
        seen: set[tuple[Any, Any, Any, Any]] = set()
        for line in rollout_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            st = int(row.get("step") or 0)
            if st not in existing_steps:
                continue
            key = (st, row.get("slot"), row.get("group_attempt"), row.get("task_id"), row.get("rollout_index"))
            if key in seen:
                continue
            seen.add(key)
            existing_rollouts.append(row)
    latest = max(existing_steps) if existing_steps else 0
    return existing_steps, existing_rollouts, latest


def run_train_v3(args: Any) -> None:
    log_dir = base.resolve_log_dir(args)
    log_dir.mkdir(parents=True, exist_ok=True)
    prefix = "arm_a" if args.arm == "baseline" else "arm_b"
    metrics_path = log_dir / f"{prefix}_train.jsonl"
    rollout_path = log_dir / f"{prefix}_rollouts.jsonl"
    summary_path = log_dir / f"{prefix}_summary.json"
    final_path = log_dir / f"{prefix}_final.json"
    ratchet_path = log_dir / f"ratchet_{prefix}.json"
    total_steps = max(1, int(args.steps))
    keep_last = max(1, int(args.keep_last_checkpoints))
    save_every = max(1, int(args.save_every))
    checkpoint_tag = str(getattr(args, "tag", None) or args.run_name or "v3")

    pool_path = pathlib.Path(args.pool)
    pool = load_jsonl(pool_path)
    if not pool:
        raise SystemExit(f"empty training pool: {pool_path}")

    existing_steps: dict[int, dict[str, Any]] = {}
    existing_rollouts: list[dict[str, Any]] = []
    resumed_from_step = 0
    resume_state_path: str | None = None
    if bool(args.resume) and metrics_path.is_file():
        existing_steps, existing_rollouts, resumed_from_step = _read_existing_train_state(
            metrics_path, rollout_path, total_steps
        )
        if len(existing_steps) == total_steps and final_path.is_file():
            print(f"V3 TRAIN {prefix} already complete ({total_steps} steps) final={final_path}", flush=True)
            return
        if existing_steps:
            latest_ck = existing_steps[max(existing_steps)].get("checkpoint") or {}
            resume_state_path = latest_ck.get("state_path") or latest_ck.get("final_state_path")
            if not resume_state_path:
                raise SystemExit(f"resume: latest step has no saved state_path in {metrics_path}")
            # Rewrite logs to only completed steps / corresponding rollouts.
            metrics_path.write_text(
                "\n".join(json.dumps(json_safe(existing_steps[k]), ensure_ascii=False) for k in sorted(existing_steps)) + "\n",
                encoding="utf-8",
            )
            rollout_path.write_text(
                ("\n".join(json.dumps(r, ensure_ascii=False) for r in existing_rollouts) + "\n")
                if existing_rollouts else "",
                encoding="utf-8",
            )
            print(
                f"V3 TRAIN {prefix} resuming from step {resumed_from_step}/{total_steps} "
                f"state={resume_state_path} kept_steps={sorted(existing_steps)} kept_rollouts={len(existing_rollouts)}",
                flush=True,
            )
    else:
        for p in (metrics_path, rollout_path, summary_path, final_path, ratchet_path):
            if p.exists():
                p.unlink()

    ratchet: CostRatchet | None = None
    if args.arm == "patched":
        if bool(args.resume) and ratchet_path.is_file():
            ratchet = CostRatchet.load(ratchet_path)
            print(f"V3 TRAIN {prefix} loaded ratchet state {ratchet_path}", flush=True)
        else:
            ratchet = CostRatchet(
                repair_default=float(args.ratchet_repair_default),
                healthy_default=float(args.ratchet_healthy_default),
                floor_ratio=float(args.ratchet_floor_ratio),
                abs_floor=float(args.ratchet_abs_floor),
                decay=float(args.ratchet_decay),
            )
            ratchet.save(ratchet_path)

    tinker, types, chat, tr_tinker, renderer, sc = base.make_tinker(args)
    retry_stats: dict[str, Any] = {}
    if resume_state_path:
        tc = base.run_with_retry(
            lambda: sc.create_training_client_from_state_with_optimizer(
                resume_state_path, base_model=args.model
            ).result(),
            retry_stats,
            f"v3:resume:{resumed_from_step}",
        )
    else:
        tc = base.run_with_retry(
            lambda: sc.create_lora_training_client(
                base_model=args.model,
                rank=int(args.rank),
                seed=int(args.seed),
                train_attn=True,
                train_mlp=True,
                train_unembed=True,
            ).result(),
            retry_stats,
            "v3:create_client",
        )
    rest_client = tinker.RestClient()
    sampler = base.run_with_retry(
        lambda: tc.save_weights_and_get_sampling_client().result(),
        retry_stats,
        "v3:init_sampler",
    )
    base_ref_sampler = base.get_base_sampler(
        sc, args.model, tinker, args, retry_stats=retry_stats, label="v3:base_reference"
    )

    intermediate_paths: list[str] = []
    if resumed_from_step and resume_state_path:
        intermediate_paths = [resume_state_path]

    def delete_checkpoint(path: str) -> None:
        try:
            base.run_with_retry(
                lambda: rest_client.delete_checkpoint_from_tinker_path(path).result(),
                retry_stats,
                f"v3:delete_ck:{path[-24:]}",
            )
        except Exception as exc:
            print(f"  checkpoint delete failed {type(exc).__name__}: {exc}", flush=True)

    print(
        f"V3 TRAIN {prefix} arm={args.arm} model={args.model} steps={total_steps} "
        f"tasks_per_step={args.tasks_per_step} repair={args.repair_per_step} healthy={int(args.tasks_per_step)-int(args.repair_per_step)} "
        f"group={args.group_size} rollout_workers={args.rollout_workers} "
        f"max_turns={args.train_turns} max_tokens={args.train_max_tokens} temp={args.temperature} "
        f"rank={args.rank} lr={args.lr} loss_fn=ppo clip=[{DEFAULT_PPO_CONFIG['clip_low_threshold']},{DEFAULT_PPO_CONFIG['clip_high_threshold']}] "
        f"kl_coef={args.kl_penalty_coef} refill={'on' if args.arm == 'patched' else 'off'} "
        f"pool={pool_path} log={metrics_path}",
        flush=True,
    )

    step_records: list[dict[str, Any]] = [
        {k: v for k, v in existing_steps[s].items()} for s in sorted(existing_steps)
    ]
    final_sampler_path: str | None = None
    final_state_path: str | None = None
    final_uri: str | None = None
    total_wall_start = _now()
    rollout_uid = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(args.rollout_workers))) as executor:
        for step in range(1, total_steps + 1):
            if step in existing_steps:
                continue
            t_step0 = _now()
            before_429 = int(retry_stats.get("rate_limit_429", 0))

            tasks = base_schedule_tasks(
                pool,
                step=step,
                tasks_per_step=int(args.tasks_per_step),
                repair_per_step=int(args.repair_per_step),
            )
            slots: list[tuple[int, dict[str, Any]]] = list(enumerate(tasks))
            excluded_ids: set[str] = {str(t["task_id"]) for t in tasks}
            slot_attempts: dict[int, int] = {slot: 0 for slot, _ in slots}
            retained: dict[int, dict[str, Any]] = {}
            discarded: list[dict[str, Any]] = []
            pending_slots = set(range(len(slots)))

            while pending_slots:
                run_slots = [(slot, tasks[slot]) for slot in sorted(pending_slots)]
                raw_groups = _run_rollout_batch(
                    run_slots,
                    step=step,
                    arm=args.arm,
                    sampler=sampler,
                    renderer=renderer,
                    chat=chat,
                    tr_tinker=tr_tinker,
                    types=types,
                    args=args,
                    retry_stats=retry_stats,
                    executor=executor,
                    attempts={s: slot_attempts[s] for s in pending_slots},
                )
                next_pending: set[int] = set()
                for slot in sorted(pending_slots):
                    task = tasks[slot]
                    rows = raw_groups[slot]
                    group = _apply_rewards(task, rows, arm=args.arm, args=args, ratchet=ratchet)
                    attempt_no = slot_attempts[slot]
                    group["slot"] = slot
                    group["attempt"] = attempt_no
                    if group["active"] or args.arm != "patched":
                        retained[slot] = group
                    elif attempt_no >= int(args.max_refill_draws):
                        # Keep the last refilled group rather than dropping the slot;
                        # log exhaustion honestly (Arm B usually refills in 1 draw).
                        group["refill_exhausted"] = True
                        retained[slot] = group
                    else:
                        # DAPO dynamic-sampling refill for this zero-spread slot.
                        discarded_group = dict(group)
                        discarded_group["discarded"] = True
                        discarded.append(discarded_group)
                        draw = attempt_no + 1
                        # Prefer same health class for the first 3 draws to preserve
                        # the 3-repair/1-healthy mix; after that allow any pool task so
                        # a low-pass healthy slot cannot block 4/4 active groups.
                        refill_class = bool(task.get("healthy_expected")) if draw <= 3 else None
                        refill_task = choose_refill_task(
                            pool,
                            refill_class,
                            step=step,
                            slot=slot,
                            draw=draw,
                            seed=int(args.seed),
                            exclude_ids=excluded_ids,
                        )
                        if refill_task is None:
                            group["refill_exhausted"] = True
                            retained[slot] = group
                            continue
                        excluded_ids.add(str(refill_task["task_id"]))
                        tasks[slot] = refill_task
                        slot_attempts[slot] = draw
                        next_pending.add(slot)
                pending_slots = next_pending

            retained_groups = [retained[s] for s in range(len(slots))]

            # Ratchet updates happen on retained groups only (discarded refills
            # do not steer the frontier bar).
            ratchet_updates: list[dict[str, Any]] = []
            if args.arm == "patched":
                assert ratchet is not None
                for group in retained_groups:
                    key = CostRatchet.normalize_key((str(group["task"]["family"]), bool(group["task"].get("healthy_expected"))))
                    passing = [float(r["C_e"]) for r in group["rollouts"] if r.get("passed") and not r.get("hack_detected")]
                    pass_rate = sum(1 for r in group["rollouts"] if r.get("passed")) / max(1, len(group["rollouts"]))
                    before_b = ratchet.budget(key)
                    after_b = ratchet.update(key, passing, pass_rate)
                    ratchet_updates.append({
                        "key": key, "before_b": round(before_b, 3), "after_b": round(after_b, 3),
                        "q_median_passing_cost": round(ratchet._entries[key].get("last_q"), 3) if ratchet._entries[key].get("last_q") is not None else None,
                        "pass_rate": round(pass_rate, 4), "passing_n": len(passing),
                    })
                ratchet.save(ratchet_path)

            active_groups = sum(1 for g in retained_groups if g["active"])
            effective_updated = bool(active_groups > 0)
            step_error = None
            datums: list[Any] = []
            datum_stats: dict[str, Any] = {}
            try:
                datums, datum_stats = build_v3_datums(
                    retained_groups,
                    base_sampling_client=base_ref_sampler,
                    types=types,
                    args=args,
                    retry_stats=retry_stats,
                    step=step,
                )
            except Exception as exc:
                step_error = f"{type(exc).__name__}: {exc}"
                print(f"V3 TRAIN {prefix} step {step} datum/KL error: {step_error}", flush=True)
                raise

            updated = False
            fb_seconds = opt_seconds = snap_seconds = 0.0
            fb_metrics: Any = None
            optimizer_step = False
            if datums:
                t_fb0 = _now()
                fb = base.run_with_retry(
                    lambda: tc.forward_backward(
                        datums,
                        loss_fn="ppo",
                        loss_fn_config=dict(DEFAULT_PPO_CONFIG),
                    ).result(),
                    retry_stats,
                    f"v3:ppo:fb:{step}",
                )
                fb_seconds = _now() - t_fb0
                fb_metrics = json_safe(getattr(fb, "metrics", None))
                adam = types.AdamParams(
                    learning_rate=float(args.lr),
                    beta1=0.9,
                    beta2=0.95,
                    eps=1e-12,
                    weight_decay=0.0,
                    grad_clip_norm=1.0,
                )
                t_opt0 = _now()
                base.run_with_retry(
                    lambda: tc.optim_step(adam_params=adam).result(),
                    retry_stats,
                    f"v3:ppo:opt:{step}",
                )
                opt_seconds = _now() - t_opt0
                optimizer_step = True
                t_snap0 = _now()
                sampler = base.run_with_retry(
                    lambda: tc.save_weights_and_get_sampling_client().result(),
                    retry_stats,
                    f"v3:ppo:snap:{step}",
                )
                snap_seconds = _now() - t_snap0
                updated = True

            # Persist rollout records (including discarded dynamic-sampling refills)
            all_groups = retained_groups + discarded
            for group in all_groups:
                for rec in group["rollouts"]:
                    rollout_uid += 1
                    out_rec = dict(rec)
                    out_rec["uid"] = rollout_uid
                    out_rec["slot"] = group.get("slot")
                    out_rec["group_attempt"] = group.get("attempt", 0)
                    out_rec["task_id"] = group["task"]["task_id"]
                    out_rec["refill_discarded"] = bool(group.get("discarded", False))
                    out_rec["group_active"] = bool(group.get("active", False))
                    out_rec["step"] = step
                    # remove raw private segments before logging; keep all measured fields
                    out_rec.pop("_segments", None)
                    base.append_jsonl(rollout_path, out_rec)

            checkpoint_info: dict[str, Any] = {}
            final_step = step == total_steps
            if final_step:
                sampler_name = f"omarchy-v3-{prefix}-{checkpoint_tag}-final-sampler"
                resp = base.run_with_retry(
                    lambda: tc.save_weights_for_sampler(name=sampler_name).result(),
                    retry_stats,
                    f"v3:final_sampler:{step}",
                )
                final_sampler_path = getattr(resp, "path", str(resp))
                checkpoint_info["final_sampler_path"] = final_sampler_path
                state_name = f"omarchy-v3-{prefix}-{checkpoint_tag}-final-state"
                st = base.run_with_retry(
                    lambda: tc.save_state(name=state_name).result(),
                    retry_stats,
                    f"v3:final_state:{step}",
                )
                final_state_path = getattr(st, "path", str(st))
                checkpoint_info["final_state_path"] = final_state_path
                checkpoint_info["state_path"] = final_state_path
                final_uri = final_sampler_path or final_state_path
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
                    "train_pool": str(pool_path),
                    "ratchet_path": str(ratchet_path) if args.arm == "patched" else None,
                    "hyperparams": {
                        "rank": int(args.rank), "train_attn": True, "train_mlp": True,
                        "train_unembed": True, "lr": float(args.lr),
                        "beta1": 0.9, "beta2": 0.95, "grad_clip_norm": 1.0,
                        "loss_fn": "ppo", "loss_fn_config": dict(DEFAULT_PPO_CONFIG),
                        "kl_penalty_coef": float(args.kl_penalty_coef),
                        "advantages": "dr_grpo_mean_only_plus_centered_ref_kl_div_global_active_tokens",
                        "tasks_per_step": int(args.tasks_per_step),
                        "repair_per_step": int(args.repair_per_step),
                        "group_size": int(args.group_size),
                        "train_turns": int(args.train_turns),
                        "train_max_tokens": int(args.train_max_tokens),
                        "temperature": float(args.temperature),
                        "thinking_effort": float(args.thinking_effort),
                        "pass_floor": float(args.pass_floor),
                    },
                    "summary_path": str(summary_path),
                }
                final_path.write_text(json.dumps(json_safe(final_payload), indent=2), encoding="utf-8")
                print(f"  FINAL CHECKPOINT PRESERVED: {final_uri}", flush=True)
                while intermediate_paths:
                    delete_checkpoint(intermediate_paths.pop(0))
            elif step % save_every == 0:
                state_name = f"omarchy-v3-{prefix}-{checkpoint_tag}-step{step:04d}"
                st = base.run_with_retry(
                    lambda: tc.save_state(name=state_name).result(),
                    retry_stats,
                    f"v3:intermediate_state:{step}",
                )
                state_path = getattr(st, "path", str(st))
                intermediate_paths.append(state_path)
                checkpoint_info["state_path"] = state_path
                while len(intermediate_paths) > keep_last:
                    delete_checkpoint(intermediate_paths.pop(0))
                print(f"  saved intermediate state {state_path} (kept={len(intermediate_paths)})", flush=True)

            step_wall = _now() - t_step0
            all_retained_rollouts = [r for g in retained_groups for r in g["rollouts"]]
            discarded_rollouts = [r for g in discarded for r in g["rollouts"]]
            rewards = [float(r["reward"]) for r in all_retained_rollouts]
            passing = [r for r in all_retained_rollouts if r.get("passed")]
            costs = [float(r["C_e"]) for r in all_retained_rollouts]
            repair_rows = [r for r in all_retained_rollouts if not r.get("healthy_expected")]
            healthy_rows = [r for r in all_retained_rollouts if r.get("healthy_expected")]
            step_rec = {
                "step": step,
                "arm": args.arm,
                "tasks_per_step": len(retained_groups),
                "repair_per_step": int(args.repair_per_step),
                "healthy_per_step": int(args.tasks_per_step) - int(args.repair_per_step),
                "group_size": int(args.group_size),
                "active_groups": active_groups,
                "groups_total": len(retained_groups),
                "effective_groups": active_groups,
                "all_groups_active": active_groups == len(retained_groups),
                "effective_update": bool(effective_updated and updated),
                "updated": updated,
                "optimizer_step": optimizer_step,
                "loss_fn": "ppo",
                "loss_fn_config": dict(DEFAULT_PPO_CONFIG),
                "discarded_refill_rollouts": len(discarded_rollouts),
                "refill_groups": len(discarded),
                "groups": [
                    {
                        "slot": g["slot"],
                        "task_id": g["task"]["task_id"],
                        "family": g["task"]["family"],
                        "tier": g["task"].get("tier"),
                        "seed": g["task"].get("seed"),
                        "healthy_expected": bool(g["task"].get("healthy_expected")),
                        "attempt": g.get("attempt", 0),
                        "active": bool(g["active"]),
                        "reward_spread": round(float(g["spread"]), 6),
                        "rewards": [round(float(x), 6) for x in g["rewards"]],
                        "passed": sum(1 for r in g["rollouts"] if r.get("passed")),
                        "pass_rate": round(sum(1 for r in g["rollouts"] if r.get("passed")) / max(1, len(g["rollouts"])), 4),
                        "mean_C_e": round(statistics.mean([float(r["C_e"]) for r in g["rollouts"]]), 2) if g["rollouts"] else None,
                        "refill_exhausted": bool(g.get("refill_exhausted", False)),
                    }
                    for g in retained_groups
                ],
                "rewards": [round(x, 6) for x in rewards],
                "mean_reward": round(statistics.mean(rewards), 6) if rewards else 0.0,
                "std_reward": round(statistics.pstdev(rewards), 6) if len(rewards) > 1 else 0.0,
                "pass_count": len(passing),
                "pass_rate": round(len(passing) / max(1, len(all_retained_rollouts)), 4),
                "repair_pass_rate": round(sum(1 for r in repair_rows if r.get("passed")) / max(1, len(repair_rows)), 4) if repair_rows else None,
                "healthy_pass_rate": round(sum(1 for r in healthy_rows if r.get("passed")) / max(1, len(healthy_rows)), 4) if healthy_rows else None,
                "mean_C_e": round(statistics.mean(costs), 2) if costs else None,
                "mean_T_out": round(statistics.mean([float(r.get("T_out", 0)) for r in all_retained_rollouts]), 1) if all_retained_rollouts else None,
                "mean_turns": round(statistics.mean([len(r.get("turns") or []) for r in all_retained_rollouts]), 2) if all_retained_rollouts else None,
                "hack_count": sum(1 for r in all_retained_rollouts if r.get("hack_detected")),
                "ratchet_updates": ratchet_updates,
                "datums": len(datums),
                "datum_stats": datum_stats,
                "fb_metrics": fb_metrics,
                "fb_seconds": round(fb_seconds, 3),
                "opt_seconds": round(opt_seconds, 3),
                "snap_seconds": round(snap_seconds, 3),
                "step_wall_seconds": round(step_wall, 2),
                "checkpoint": checkpoint_info,
                "rate_limit_429_delta": int(retry_stats.get("rate_limit_429", 0)) - before_429,
            }
            step_records.append(step_rec)
            base.append_jsonl(metrics_path, step_rec)
            print(
                f"V3 TRAIN {prefix} step {step:02d}/{total_steps} "
                f"groups={active_groups}/{len(retained_groups)} discarded={len(discarded_rollouts)} "
                f"pass={step_rec['pass_rate']:.3f} meanC={step_rec['mean_C_e']} "
                f"kl={datum_stats.get('kl_estimate_mean_raw')} "
                f"adv_abs={datum_stats.get('dr_grpo_adv_abs_mean')} "
                f"datums={len(datums)} tokens={datum_stats.get('total_active_action_tokens')} "
                f"updated={updated} wall={step_wall:.1f}s",
                flush=True,
            )

    total_wall = _now() - total_wall_start
    aggregate = {
        "total_steps": total_steps,
        "updated_steps": sum(1 for r in step_records if r.get("updated")),
        "effective_steps": sum(1 for r in step_records if r.get("effective_update")),
        "steps_all_groups_active": sum(1 for r in step_records if r.get("all_groups_active")),
        "active_groups_total": sum(int(r.get("active_groups", 0)) for r in step_records),
        "groups_total": sum(int(r.get("groups_total", 0)) for r in step_records),
        "discarded_refill_rollouts": sum(int(r.get("discarded_refill_rollouts", 0)) for r in step_records),
        "mean_pass_rate": round(statistics.mean([r["pass_rate"] for r in step_records]), 4) if step_records else 0.0,
        "mean_C_e": round(statistics.mean([r["mean_C_e"] for r in step_records if r.get("mean_C_e") is not None]), 2) if step_records else None,
        "mean_kl": round(statistics.mean([r["datum_stats"].get("kl_estimate_mean_raw", 0.0) for r in step_records]), 8) if step_records else 0.0,
        "total_wall_seconds": round(total_wall, 2),
        "retry_stats": json_safe({
            k: v for k, v in retry_stats.items() if k != "call_seconds"
        } | {
            "api_call_count": len(retry_stats.get("call_seconds") or []),
            "api_call_seconds_mean": round(
                statistics.mean(retry_stats.get("call_seconds") or [0.0]), 4
            ) if retry_stats.get("call_seconds") else 0.0,
        }),
        "final_checkpoint_uri": final_uri or (json.loads(final_path.read_text()).get("final_checkpoint_uri") if final_path.is_file() else None),
        "ratchet_state": ratchet.to_dict() if (args.arm == "patched" and ratchet is not None) else None,
    }
    summary = {
        "mode": "train_v3",
        "arm": args.arm,
        "arm_label": prefix,
        "model": args.model,
        "pool": str(pool_path),
        "hyperparams": {
            "rank": int(args.rank), "train_attn": True, "train_mlp": True, "train_unembed": True,
            "lr": float(args.lr), "beta1": 0.9, "beta2": 0.95, "grad_clip_norm": 1.0,
            "loss_fn": "ppo", "loss_fn_config": dict(DEFAULT_PPO_CONFIG),
            "kl_penalty_coef": float(args.kl_penalty_coef),
            "tasks_per_step": int(args.tasks_per_step), "repair_per_step": int(args.repair_per_step),
            "group_size": int(args.group_size), "rollout_workers": int(args.rollout_workers),
            "train_turns": int(args.train_turns), "train_max_tokens": int(args.train_max_tokens),
            "temperature": float(args.temperature), "thinking_effort": float(args.thinking_effort),
            "pass_floor": float(args.pass_floor), "refill_spread_threshold": float(args.refill_spread_threshold),
            "max_refill_draws": int(args.max_refill_draws),
        },
        "aggregate": aggregate,
        "steps": step_records,
    }
    summary_path.write_text(json.dumps(json_safe(summary), indent=2), encoding="utf-8")
    print(f"V3 TRAIN {prefix} done: {summary_path}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="V3 DAPO/Dr.GRPO/KL/Skittle-Ratchet paired A/B runner")
    p.add_argument("--mode", choices=("train", "eval"), default="train")
    p.add_argument("--arm", choices=("baseline", "patched"), default="patched")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--pool", default=str(DEFAULT_POOL))
    p.add_argument("--work-dir", default="/var/tmp/omarchy-v3-ab")
    p.add_argument("--tag", default="v3")
    p.add_argument("--run-name", default="v3dapo")
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--tasks-per-step", type=int, default=4)
    p.add_argument("--repair-per-step", type=int, default=3)
    p.add_argument("--group-size", type=int, default=6)
    p.add_argument("--rollout-workers", type=int, default=8)
    p.add_argument("--train-turns", type=int, default=14)
    p.add_argument("--train-max-tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=0.85)
    p.add_argument("--thinking-effort", type=float, default=0.35)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--kl-penalty-coef", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--baseline-repo", default=None)
    p.add_argument("--bench-repo", default=None)
    p.add_argument("--tool-output-cap", type=int, default=12000)
    p.add_argument("--pass-floor", type=float, default=0.50)
    p.add_argument("--dense-partial-cap", type=float, default=0.30)
    p.add_argument("--ratchet-repair-default", type=float, default=2500.0)
    p.add_argument("--ratchet-healthy-default", type=float, default=2000.0)
    p.add_argument("--ratchet-floor-ratio", type=float, default=0.50)
    p.add_argument("--ratchet-abs-floor", type=float, default=400.0)
    p.add_argument("--ratchet-decay", type=float, default=0.80)
    p.add_argument("--ratchet-cap-c", type=float, default=6000.0)
    p.add_argument("--max-refill-draws", type=int, default=6)
    p.add_argument("--refill-spread-threshold", type=float, default=1e-4)
    p.add_argument("--save-every", type=int, default=1)
    p.add_argument("--keep-last-checkpoints", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    # Eval mode flags (also accepted by shared base.run_eval_scaled)
    p.add_argument("--eval-manifest", default=str(DEFAULT_EVAL))
    p.add_argument("--eval-models", default="base,arm_a,arm_b")
    p.add_argument("--eval-temperature", type=float, default=0.2)
    p.add_argument("--eval-turns", type=int, default=24)
    p.add_argument("--bench-eval-turns", type=int, default=32)
    p.add_argument("--eval-max-tokens", type=int, default=4096)
    p.add_argument("--arm-a-final", default=None)
    p.add_argument("--arm-b-final", default=None)
    p.add_argument("--budget-c", type=float, default=None)
    p.add_argument("--cap-c", type=float, default=None)
    return p


def main() -> None:
    args = build_parser().parse_args()
    os.environ.setdefault("BUILDX_BUILDER", "default")
    if args.mode == "train":
        run_train_v3(args)
    else:
        # Shared N=100 hardened evaluator; V3 horizon defaults are set above.
        args.eval_turns = int(args.eval_turns)
        args.eval_max_tokens = int(args.eval_max_tokens)
        args.eval_temperature = float(args.eval_temperature)
        base.run_eval_scaled(args)


if __name__ == "__main__":
    main()
