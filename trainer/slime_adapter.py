"""Slime per-sample hooks. Use complete episodes, no partial-rollout replay."""

import math
import os

import httpx

from .async_grpo_engine import RolloutClient
from .curriculum import Task, mixed

# Explicit SGLang /generate sampling allowlist. Never forward arbitrary Slime keys.
ALLOWED_SAMPLING_PARAMS = frozenset(
    {
        "max_new_tokens",
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "presence_penalty",
        "frequency_penalty",
        "repetition_penalty",
        "sampling_seed",
        "no_stop_trim",
        "stop_token_ids",
        "stop",
        "ignore_eos",
        "skip_special_tokens",
        "spaces_between_special_tokens",
    }
)


def sanitize_sampling_params(sampling_params):
    if not isinstance(sampling_params, dict):
        raise ValueError("sampling_params must be a mapping")
    clean = {k: v for k, v in sampling_params.items() if k in ALLOWED_SAMPLING_PARAMS}
    if type(clean.get("max_new_tokens")) is not int or clean["max_new_tokens"] < 1:
        raise ValueError("max_new_tokens must be a positive integer")
    if "sampling_seed" in clean and type(clean["sampling_seed"]) is not int:
        raise ValueError("sampling_seed must be an integer")
    clean["temperature"] = 1.0
    clean.setdefault("top_p", 1.0)
    return clean


async def generate_episode(args, sample, sampling_params, evaluation=False):
    data = sample.metadata
    split = "dev" if evaluation else "train"
    if data.get("split", "train") != split or sample.response_length:
        raise ValueError("unexpected partition or partial episode")
    task = Task(data["env_family"], data["seed"], data["tier"], split)
    tokenizer = getattr(args, "tokenizer", None)
    if not hasattr(tokenizer, "apply_chat_template"):
        from slime.rollout.sglang_rollout import GenerateState

        tokenizer = GenerateState(args).tokenizer

    router = f"http://{args.sglang_router_ip}:{args.sglang_router_port}"
    env = os.environ["OMARCHY_DEV_URL" if evaluation else "OMARCHY_ENV_URL"]
    clean_params = sanitize_sampling_params(sampling_params)
    async with httpx.AsyncClient(timeout=120, trust_env=False) as http:
        client = RolloutClient(
            http,
            tokenizer,
            env,
            router,
            max_tokens=clean_params["max_new_tokens"],
            protocol_mode=getattr(args, "protocol_mode", "pi_bash"),
            tool_call_parser=getattr(args, "tool_call_parser", "qwen3_coder"),
            model=getattr(args, "served_model_name", "lfm3-1.7b-rl"),
            max_turns=getattr(args, "max_turns", 24),
            context=getattr(args, "rollout_max_context_len", None) or 16384,
            strict_version_check=getattr(args, "strict_version_check", True),
        )
        trace = await client._attempt(task, clean_params)
    sample.tokens = trace.ids
    sample.prompt = tokenizer.decode(trace.ids[: trace.prompt_len], skip_special_tokens=False)
    sample.response_length = len(trace.mask)
    sample.response = tokenizer.decode(trace.ids[trace.prompt_len :], skip_special_tokens=False)
    sample.loss_mask = trace.mask_for_loss()
    sample.rollout_log_probs = trace.logprobs
    sample.status = sample.Status.TRUNCATED if not trace.valid_for_loss else sample.Status.COMPLETED
    sample.metadata = {
        **data,
        "gym_reward": trace.reward,
        "gym_version": trace.version,
        "failure_reason": trace.failure_reason,
        "valid_for_loss": trace.valid_for_loss,
    }
    sample.reward = None  # let Slime invoke compute_reward
    return sample


# Slime cancels excess requests at the group barrier. Let finally close the sandbox.
generate_episode.abort_mode = "request"


async def compute_reward(args, sample, **kwargs):
    # Terminal /step already verified the sandbox. Never re-run or parse model text.
    reward = sample.metadata["gym_reward"]
    if (
        type(reward) not in (int, float)
        or isinstance(reward, bool)
        or not math.isfinite(float(reward))
        or not -1.0 <= float(reward) <= 1.0
    ):
        raise ValueError("expected finite terminal reward in [-1, 1]")
    return float(reward)


def keep_mixed(args, group, **kwargs):
    rewards = [s.reward for s in group if getattr(s, "metadata", {}).get("valid_for_loss", True)]
    return len(rewards) >= 2 and mixed(rewards)


def require_restraint(args, groups):
    """Slime may finish all repair groups first. Fail closed before publishing a batch."""
    tasks = (
        Task(
            d["env_family"],
            d["seed"],
            d["tier"],
            "dev" if d.get("split") == "dev" or (isinstance(d["seed"], int) and 10_000 <= d["seed"] < 100_000) else "train",
        )
        for d in (group[0].metadata for group in groups)
    )
    if not any(task.is_restraint() for task in tasks):
        raise RuntimeError("no mixed restraint group, skip update")
