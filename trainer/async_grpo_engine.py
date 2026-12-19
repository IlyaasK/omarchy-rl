"""Grouped SGLang rollouts and differentiable, action-only policy objectives."""

import asyncio
import json
import math
import os
from collections import Counter
from dataclasses import asdict, dataclass, field

import httpx
import torch

from .chat import parse_turn, tool_delta
from .curriculum import Task, mixed

MASKED_FAILURE_REASONS = (
    "truncated",
    "timeout",
    "transport_error",
    "version_mismatch",
    "token_stream_error",
    "abort",
    "invalid_reward",
    "close_error",
    "protocol_error",
)
FAILURE_REASONS = ("ok", "malformed", *MASKED_FAILURE_REASONS)
SAMPLING = dict(
    temperature=1.0,
    top_p=1.0,
    top_k=-1,
    min_p=0.0,
    repetition_penalty=1.0,
    frequency_penalty=0.0,
    presence_penalty=0.0,
    no_stop_trim=True,
)


class PolicyVersionError(RuntimeError):
    """Fail-closed policy revision mismatch or missing version metadata."""

    def __init__(self, message, trace=None):
        super().__init__(message)
        self.trace = trace


class TokenStreamError(ValueError):
    """Fail-closed SGLang token/logprob stream inconsistency."""

    def __init__(self, message, trace=None):
        super().__init__(message)
        self.trace = trace


def failure_counts(trajectories):
    counts = Counter({reason: 0 for reason in FAILURE_REASONS})
    for trace in trajectories:
        reason = trace.failure_reason if trace.failure_reason in FAILURE_REASONS else "malformed"
        counts[reason] += 1
    return dict(counts)


def attempt_seed(task_seed, attempt):
    """Deterministic per-attempt sampling seed derived from (task seed, attempt index)."""
    if type(task_seed) is not int or type(attempt) is not int or attempt < 0:
        raise ValueError("invalid attempt seed inputs")
    return ((task_seed * 1_000_003) ^ ((attempt + 1) * 2_654_435_761)) & 0x7FFFFFFF


def advantages(rewards):
    """Dr.GRPO centering. Never divide by group std or completion length."""
    if not mixed(rewards):
        raise ValueError("resample constant group")
    values = torch.as_tensor(rewards, dtype=torch.float32)
    return values - values.mean()


def policy_loss(
    current,
    behavior,
    mask,
    advantage,
    *,
    algorithm="dr_grpo",
    reference=None,
    beta=0.0,
    low=0.2,
    high=0.28,
    denominator,
    outlier_log_ratio=math.inf,
):
    """Sum one trajectory's terms over a shared *batch* denominator."""
    if denominator <= 0 or beta < 0 or not 0 <= low <= 1 or high < 0:
        raise ValueError("invalid normalization, clipping or KL coefficient")
    mask = torch.as_tensor(mask, device=current.device)
    if (
        current.ndim != 1
        or current.shape != mask.shape
        or not ((mask == 0) | (mask == 1)).all()
        or not mask.any()
    ):
        raise ValueError("expected a nonempty binary action mask aligned to logprobs")
    active = mask.bool()

    def select(logps):
        x = torch.as_tensor(logps, device=current.device)
        if x.shape != mask.shape:
            raise ValueError("misaligned logprobs")
        return x[active].float()

    new = select(current)
    diff = new - select(behavior).detach()
    if not torch.isfinite(diff).all():
        raise ValueError("nonfinite log ratio")
    keep = diff.abs() <= outlier_log_ratio
    kept_count = int(keep.sum().item())
    masked_outliers = int(active.sum().item()) - kept_count
    effective_denominator = float(denominator) - masked_outliers
    if kept_count <= 0 or effective_denominator <= 0:
        raise ValueError("no unmasked action tokens after outlier masking")
    ratio = diff.masked_fill(~keep, 0).exp()
    if not torch.isfinite(ratio).all() or not (ratio > 0).all():
        raise ValueError("invalid likelihood ratio")
    adv = torch.as_tensor(advantage)
    if adv.ndim == 0:
        adv = float(advantage)
    elif adv.shape == mask.shape:
        adv = adv.detach().to(current.device)[active].float()
    else:
        raise ValueError("misaligned token advantages")
    if algorithm == "cispo":
        # CISPO: stop-gradient clipped IS weights with an UPPER-only clamp
        # (stopgrad(min(r, 1 + high))), preserving the policy score gradient.
        objective = ratio.detach().clamp(max=1 + high) * adv * new
        clipped = ratio > 1 + high
    elif algorithm in ("dr_grpo", "dapo"):
        objective = torch.minimum(ratio * adv, ratio.clamp(1 - low, 1 + high) * adv)
        clipped = (ratio < 1 - low) | (ratio > 1 + high)
    else:
        raise ValueError("unknown policy objective")
    kl = torch.zeros_like(new)
    if beta:
        if reference is None:
            raise ValueError("KL requires frozen reference logprobs")
        delta = select(reference).detach() - new
        delta = delta.masked_fill(~keep, 0)
        kl = delta.expm1() - delta
    loss = (beta * kl - objective).masked_fill(~keep, 0).sum() / effective_denominator
    if not torch.isfinite(loss):
        raise ValueError("nonfinite policy loss")
    kept_ratio = ratio.detach()[keep]
    kept_clipped = clipped[keep]
    kept_kl = kl.detach()[keep]
    return loss, dict(
        tokens=kept_count,
        ratio_mean=float(kept_ratio.mean().item()) if kept_ratio.numel() else 0.0,
        max_abs_log_ratio=diff.detach().abs().max().item(),
        clipped_fraction=float(kept_clipped.float().mean().item()) if kept_clipped.numel() else 0.0,
        kl=float(kept_kl.mean().item()) if kept_kl.numel() else 0.0,
        masked_outliers=masked_outliers,
        active_tokens=int(active.sum().item()),
    )


@dataclass
class Trajectory:
    task: Task
    ids: list[int]
    prompt_len: int
    # Suffix only, including inserted observations. The prompt never receives loss.
    mask: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    reward: float = 0.0
    truncated: bool = False
    version: str | None = None
    failure_reason: str = "ok"
    error: str | None = None
    # Half-open action spans relative to mask, keyed by state BEFORE generation.
    turn_spans: list[tuple[int, int, str]] = field(default_factory=list)
    # Each turn covers [previous end, end) in ids, including new observations.
    routed_experts: list[tuple[int, str]] = field(default_factory=list)

    @property
    def valid_for_loss(self):
        return not self.truncated and self.failure_reason in ("ok", "malformed")

    def mask_for_loss(self):
        """Training action mask; zeroed when a truncated/infra-failed episode must be masked."""
        return list(self.mask) if self.valid_for_loss else [0] * len(self.mask)

    def fail(self, reason, error=None):
        if reason not in FAILURE_REASONS or reason == "ok":
            raise ValueError("invalid failure reason")
        self.failure_reason = reason
        if error is not None:
            self.error = str(error)
        if reason == "truncated":
            self.truncated = True
        return self

    def append(self, ids, logprobs=None):
        action = logprobs is not None
        if not ids or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError("invalid token ids")
        if action and (len(ids) != len(logprobs) or any(not math.isfinite(p) or p > 0 for p in logprobs)):
            raise ValueError("invalid behavior logprobs")
        self.ids.extend(ids)
        self.mask.extend([int(action)] * len(ids))
        self.logprobs.extend(logprobs if action else [0.0] * len(ids))


class RolloutClient:
    """One HTTP session, bounded parallelism, no automatic retries of stateful calls."""

    def __init__(
        self,
        http: httpx.AsyncClient,
        tokenizer,
        env_url,
        engine_url,
        *,
        workers=8,
        max_turns=8,
        max_tokens=1024,
        context=8192,
        adapter=None,
        protocol_mode="pi_bash",
        tool_call_parser="qwen3_coder",
        model="lfm3-1.7b-rl",
        strict_version_check=True,
        admin_api_key=None,
        record_turns=False,
        return_routed_experts=False,
    ):
        if min(workers, max_turns, max_tokens, context) < 1:
            raise ValueError("invalid episode limits")
        self.http, self.tokenizer = http, tokenizer
        self.env, self.engine = env_url.rstrip("/"), engine_url.rstrip("/")
        self.slots = asyncio.Semaphore(workers)
        self.max_turns, self.max_tokens, self.context = max_turns, max_tokens, context
        if protocol_mode not in ("legacy_json", "pi_bash") or tool_call_parser not in (
            "qwen3_coder",
            "inkling2",
        ):
            raise ValueError("invalid rollout protocol or tool parser")
        self.protocol_mode, self.parser, self.model = protocol_mode, tool_call_parser, model
        self.adapter = adapter
        self.record_turns = record_turns
        self.return_routed_experts = return_routed_experts
        self.weight_version = None
        self.strict_version_check = bool(strict_version_check)
        self.admin_api_key = admin_api_key if admin_api_key is not None else os.getenv("SGLANG_ADMIN_API_KEY")

    async def post(self, url, payload):
        headers = None
        if self.admin_api_key and url.startswith(self.engine + "/"):
            headers = {"Authorization": f"Bearer {self.admin_api_key}"}
        r = await self.http.post(url, json=payload, headers=headers)
        r.raise_for_status()
        return r.json() if r.content else None

    async def adapter_request(self, endpoint, **body):
        reply = await self.post(self.engine + "/" + endpoint, body)
        if not reply["success"] or (
            "new_version" in reply and reply["new_version"] != body.get("new_version")
        ):
            raise RuntimeError(f"{endpoint} failed: {reply}")

    async def update_weights_from_disk(self, model_path, weight_version):
        if not self.admin_api_key:
            raise ValueError("disk updates require SGLANG_ADMIN_API_KEY")
        reply = await self.post(
            self.engine + "/update_weights_from_disk",
            dict(model_path=str(model_path), weight_version=weight_version, flush_cache=True),
        )
        if not isinstance(reply, dict) or reply.get("success") is not True:
            raise RuntimeError(f"update_weights_from_disk failed: {reply}")
        self.weight_version = weight_version

    async def set_version(self, name):
        await self.adapter_request("update_weight_version", new_version=name, abort_all_requests=False)

    async def load_adapter(self, name, path):
        await self.adapter_request("load_lora_adapter", lora_name=name, lora_path=str(path))
        try:
            await self.set_version(name)
        except BaseException:
            await self.adapter_request("unload_lora_adapter", lora_name=name)
            raise
        old, self.adapter = self.adapter, name
        if old:
            await self.adapter_request("unload_lora_adapter", lora_name=old)

    async def prompt_ids(self, messages, tools):
        reply = await self.post(
            self.engine + "/v1/chat/completions",
            dict(
                model=self.model,
                messages=messages,
                tools=tools,
                max_tokens=1,
                temperature=0,
                return_prompt_token_ids=True,
                stream=False,
            ),
        )
        ids = reply.get("prompt_token_ids") or reply["choices"][0]["prompt_token_ids"]
        if not ids or any(type(i) is not int or i < 0 for i in ids):
            raise TokenStreamError("invalid server prompt")
        return list(ids)

    async def generate(self, trace, params):
        body = dict(input_ids=trace.ids, sampling_params=params, return_logprob=True, stream=False)
        if self.adapter:
            body["lora_path"] = self.adapter
        if self.return_routed_experts:
            start = trace.routed_experts[-1][0] if trace.routed_experts else 0
            body.update(return_routed_experts=True, routed_experts_start_len=start)
        result = await self.post(self.engine + "/generate", body)
        return self.consume(trace, result, params)

    def consume(self, trace, result, params):
        meta = result["meta_info"]
        reason = meta["finish_reason"]["type"]
        if reason not in ("stop", "length"):
            trace.fail("abort" if reason == "abort" else "protocol_error", reason)
            return ""
        try:
            rows = meta["output_token_logprobs"]
            ids = [row[1] for row in rows]
            logprobs = [row[0] for row in rows]
        except (KeyError, IndexError, TypeError) as exc:
            raise TokenStreamError("malformed output token logprob stream", trace) from exc
        if not ids:
            raise TokenStreamError("empty generation token stream", trace)
        if self.strict_version_check:
            if "output_ids" not in result:
                raise TokenStreamError("missing output_ids", trace)
            if "completion_tokens" not in meta:
                raise TokenStreamError("missing completion_tokens", trace)
        expected_ids = result.get("output_ids", ids)
        completion_tokens = meta.get("completion_tokens", len(ids))
        if (
            ids != expected_ids
            or len(ids) > params["max_new_tokens"]
            or type(completion_tokens) is not int
            or completion_tokens != len(ids)
            or any(type(token) is not int or token < 0 for token in ids)
            or any(type(lp) not in (int, float) or not math.isfinite(lp) or lp > 0 for lp in logprobs)
        ):
            raise TokenStreamError("inconsistent SGLang token stream", trace)
        version = meta.get("weight_version")
        if self.strict_version_check and (not isinstance(version, str) or not version.strip()):
            raise PolicyVersionError("missing weight_version", trace)
        if self.adapter and version != self.adapter:
            raise PolicyVersionError("adapter version mismatch", trace)
        if self.weight_version is not None and version != self.weight_version:
            raise PolicyVersionError("disk weight version mismatch", trace)
        spans_seen = False
        for key in ("prefill_weight_versions", "weight_versions"):
            spans = meta.get(key)
            if spans is None:
                continue
            spans_seen = True
            if not isinstance(spans, list) or not spans:
                raise PolicyVersionError(f"empty {key}", trace)
            for span in spans:
                if not isinstance(span, dict) or span.get("version") != version:
                    raise PolicyVersionError("policy changed within generation", trace)
        if self.strict_version_check and not spans_seen:
            raise PolicyVersionError("missing span weight versions", trace)
        if (trace.mask or trace.version is not None) and version != trace.version:
            raise PolicyVersionError("policy changed within episode", trace)
        if self.return_routed_experts:
            payload = meta.get("routed_experts")
            if not isinstance(payload, str) or not payload:
                raise TokenStreamError("missing routed_experts", trace)
            trace.routed_experts.append((len(trace.ids) + len(ids) - 1, payload))
        trace.version = version
        trace.append(ids, logprobs)
        if reason == "length":
            trace.fail("truncated", "finish_reason=length")
        return self.tokenizer.decode(ids, skip_special_tokens=self.protocol_mode == "legacy_json")

    async def episode(self, task: Task, sampling=None):
        async with self.slots:
            payload = asdict(task)
            payload.pop("split")
            payload["mode"] = self.protocol_mode
            reset = await self.post(self.env + "/episodes/reset", payload)
            url = self.env + "/episodes/" + reset["episode_id"]
            trace = Trajectory(task, [], 0)
            try:
                async with asyncio.timeout(1800):
                    await self._play(trace, reset, url, sampling or {})
            finally:
                try:
                    await self.post(url + "/close", {})
                except Exception as exc:
                    trace.fail("close_error", exc)
            return trace

    def legacy_prompt(self, reset):
        instruction = (
            "Return exactly one JSON tool call per turn, e.g. "
            '{"name":"submit","arguments":{}}. Submit when done. Tools: '
            + json.dumps(reset["tools"])
            + "\n"
            + reset["observation"]
        )
        ids = list(
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": instruction}],
                tokenize=True,
                add_generation_prompt=True,
                return_dict=False,
            )
        )
        return ids

    async def _play(self, trace, reset, url, sampling):
        pi = self.protocol_mode == "pi_bash"
        if pi:
            messages, tools = reset["messages"], reset["tools"]
            ids = await self.prompt_ids(messages, tools)
        else:
            ids = self.legacy_prompt(reset)
        if not ids or sampling.get("temperature", 1) != 1:
            raise ValueError("expected nonempty prompt and temperature 1")
        trace.ids, trace.prompt_len = ids, len(ids)
        if self.record_turns:
            from .gigpo import anchor_hash

            initial = [m.get("content", "") for m in messages] if pi else [reset["observation"]]
            anchor = anchor_hash(0, "reset", initial)
        for turn in range(self.max_turns):
            budget = min(self.max_tokens - sum(trace.mask), self.context - len(trace.ids))
            if budget <= 0:
                return trace.fail("truncated", "token or context budget")
            params = {**sampling, **SAMPLING, "max_new_tokens": budget}
            if "sampling_seed" in params:
                params["sampling_seed"] = (params["sampling_seed"] + turn) & 0x7FFFFFFF
            start = len(trace.mask)
            text = await self.generate(trace, params)
            if self.record_turns:
                trace.turn_spans.append((start, len(trace.mask), anchor))
            if not trace.valid_for_loss:
                return
            try:
                if pi:
                    visible, calls = parse_turn(text, self.parser, turn)
                    payload = dict(
                        assistant_text=visible,
                        tool_calls=calls,
                        finish_reason="tool_calls" if calls else "stop",
                    )
                else:
                    action = json.loads(text)
                    if (
                        not isinstance(action, dict)
                        or action.get("name") not in ("bash", "read_file", "write_file", "submit")
                        or not isinstance(action.get("arguments"), dict)
                    ):
                        raise ValueError("invalid tool-call shape")
                    payload = {"action": action}
            except ValueError as exc:
                return trace.fail("malformed", exc)
            step = await self.post(url + ("/turn" if pi else "/step"), payload)
            if pi:
                done = step["done"]
                if done and step["termination"] != "stop":
                    return trace.fail("truncated", step["termination"])
                if done == bool(calls):
                    return trace.fail("protocol_error", "unexpected turn termination")
            else:
                if step["truncated"]:
                    return trace.fail("truncated", "environment truncated")
                done = step["terminated"]
            if done:
                reward = step.get("reward")
                if (
                    type(reward) not in (int, float)
                    or isinstance(reward, bool)
                    or not math.isfinite(float(reward))
                    or not -1.0 <= float(reward) <= 1.0
                ):
                    return trace.fail("invalid_reward", "expected finite reward in [-1, 1]")
                trace.reward = float(reward)
                return
            if turn + 1 == self.max_turns:
                return trace.fail("truncated", "turn budget exhausted")
            if pi:
                messages.append(dict(role="assistant", content=visible, tool_calls=calls))
                responses = step["tool_messages"]
                if len(responses) != len(calls):
                    return trace.fail("protocol_error", "missing tool response")
                obs = tool_delta(self.tokenizer, messages, tools, responses)
                messages.extend(responses)
            else:
                obs = self.tokenizer.encode(
                    "\nObservation: " + json.dumps(step["observation"]) + "\nNext JSON tool call:\n",
                    add_special_tokens=False,
                )
            if len(trace.ids) + len(obs) >= self.context or sum(trace.mask) == self.max_tokens:
                return trace.fail("truncated", "token or context budget exhausted")
            if self.record_turns:
                signature = [call["function"] for call in calls] if pi else action
                observed = [r["content"] for r in responses] if pi else [step["observation"]]
                anchor = anchor_hash(turn + 1, signature, observed)
            trace.append(obs)

    def _failed_trace(self, task, reason, error=None):
        trace = Trajectory(task, [], 0, failure_reason=reason, error=None if error is None else str(error))
        return trace

    async def _attempt(self, task, sampling):
        """Run one attempt, converting infra/timeout/protocol failures into tagged rejected traces."""
        try:
            return await self.episode(task, sampling)
        except PolicyVersionError as exc:
            trace = exc.trace
            if trace is None:
                trace = Trajectory(task, [], 0)
            return trace.fail("version_mismatch", exc)
        except TokenStreamError as exc:
            trace = exc.trace
            if trace is None:
                trace = Trajectory(task, [], 0)
            return trace.fail("token_stream_error", exc)
        except (TimeoutError, httpx.TimeoutException) as exc:
            return self._failed_trace(task, "timeout", exc)
        except httpx.HTTPError as exc:
            return self._failed_trace(task, "transport_error", exc)
        except (
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            AttributeError,
            RuntimeError,
            OverflowError,
        ) as exc:
            return self._failed_trace(task, "protocol_error", exc)

    async def batch(self, curriculum, groups=4, k=4, max_rounds=8):
        """Refill rejected slots by category. Never silently lose the restraint group.

        Every attempt receives an explicit deterministic sampling seed derived from its task
        seed and attempt index. Timed-out and transport-failed attempts are returned as tagged,
        loss-masked trajectories instead of aborting unrelated attempts.
        """
        if k < 2:
            raise ValueError("k must be at least two")
        pending = curriculum.batch(groups)
        accepted = []
        for _ in range(max_rounds):
            async with asyncio.TaskGroup() as pool:
                jobs = [
                    [
                        pool.create_task(
                            self._attempt(task, {"sampling_seed": attempt_seed(task.seed, attempt)})
                        )
                        for attempt in range(k)
                    ]
                    for task in pending
                ]
            rejected = []
            for task, row in zip(pending, jobs, strict=True):
                group = [job.result() for job in row]
                if curriculum.record(task, [x.reward if x.valid_for_loss else None for x in group]):
                    accepted.append(group)
                else:
                    rejected.append(task.is_restraint())
            if not rejected:
                versions = {
                    x.version for g in accepted for x in g if x.valid_for_loss and x.version is not None
                }
                if len(versions) != 1:
                    raise RuntimeError("mixed policy versions")
                return accepted
            pending = [curriculum.draw(r) for r in rejected]
        # Refill exhaustion cleanly skips this optimizer update instead of
        # crashing the trainer with an uncaught RuntimeError.
        return None
