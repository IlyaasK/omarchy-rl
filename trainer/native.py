"""Small single-device LoRA learner. No model loads until explicitly invoked."""

import argparse
import asyncio
import json
import math
import os
import re
import shutil
from contextlib import nullcontext
from pathlib import Path

import httpx
import torch
import yaml

from . import inkling_r3
from .async_grpo_engine import RolloutClient, advantages, failure_counts, policy_loss
from .curriculum import Curriculum, Task
from .gigpo import token_advantages

CONFIG = Path(__file__).with_name("configs") / "omarchy_rl_config.yaml"
RL_EXPORTS = Path("/rl_exports")
DEFAULT_ANCHOR_TOKEN_SHARE = 0.25


def resolve_config(cfg, model_name):
    """Return a merged config for one model arm (per-model RL overrides win).

    Switching ``dr_grpo`` / ``dapo`` / ``cispo`` never changes the token denominator:
    every arm accumulates policy losses over the same active action-token count.
    """
    models = cfg.get("models", {})
    if model_name not in models:
        raise ValueError(f"unknown model profile: {model_name}")
    profile = models[model_name]
    merged = {k: v for k, v in cfg.items() if k != "models"}
    merged.update({k: v for k, v in profile.items() if k not in ("targets", "class")})
    merged["targets"] = profile["targets"]
    merged["class"] = profile["class"]
    merged["workers"] = profile.get("workers", merged.get("workers"))
    merged["low"] = merged.get("low", merged.get("clip_low", 0.20))
    merged["high"] = merged.get("high", merged.get("clip_high", 0.28))
    if merged.get("max_tokens") is None:
        merged["max_tokens"] = merged.get("max_action_tokens_total")
    if merged.get("context") is None:
        merged["context"] = merged.get("context_length")
    model_name_key = model_name
    return merged | {"model": model_name_key}


def trace_routes(trace):
    """SGLang returns int32 top-8 rows for all causal inputs except the last sampled id."""
    parts = []
    start = 0
    for end, payload in trace.routed_experts:
        if not start < end <= len(trace.ids) - 1:
            raise ValueError("invalid routed_experts span")
        # Count ordered visits, including repeated gates. Replay checks actual model coverage.
        size = len(payload.rstrip("=")) * 3 // 4
        visits = size // (4 * 8 * (end - start))
        if parts and visits != parts[0].size(1):
            raise ValueError("inconsistent routed_experts visits")
        parts.append(inkling_r3.decode_routed_experts(payload, num_tokens=end - start, num_layers=visits))
        start = end
    if not parts or start != len(trace.ids) - 1:
        raise ValueError("incomplete routed_experts")
    return torch.cat(parts)


def score(model, ids, prompt_len, mask, routes=None):
    """Select causal predecessors before computing native logits. No padding/packing."""
    if prompt_len < 1 or len(ids) != prompt_len + len(mask) or not any(mask):
        raise ValueError("invalid causal span")
    x = torch.tensor([ids], device=next(model.parameters()).device)
    active = torch.as_tensor(mask, device=x.device).bool()
    positions = active.nonzero().flatten() + prompt_len - 1
    if getattr(getattr(model, "config", None), "model_type", None) == "lfm3":
        # Match --enable-fp32-lm-head without converting the tied input embedding.
        base = model.get_base_model()
        hidden = base.model(input_ids=x, use_cache=False).last_hidden_state[0, positions]
        logits = torch.nn.functional.linear(hidden.float(), base.lm_head.weight.float())
    else:
        replay = nullcontext()
        if routes is not None:
            replay = inkling_r3.replay_routed_experts(model, routes)
        with replay:
            inputs = x if routes is None else x[:, :-1]
            logits = model(input_ids=inputs, use_cache=False, logits_to_keep=positions).logits[0].float()
    lp = logits.log_softmax(-1).gather(1, x[0, positions + 1, None]).flatten()
    return torch.zeros_like(active, dtype=lp.dtype).masked_scatter(active, lp)


@torch.no_grad()
def reference_score(model, trace, routes=None):
    args = (trace.ids, trace.prompt_len, trace.mask, routes)
    if "sft_reference" not in getattr(model, "peft_config", {}):
        with model.disable_adapter():
            return score(model, *args)
    try:
        model.set_adapter("sft_reference")
        return score(model, *args)
    finally:
        model.set_adapter("default")


def check_parity(deltas, cfg):
    values = torch.cat(deltas)
    metrics = dict(
        mean_abs_log_ratio=values.mean().item(),
        p95_abs_log_ratio=values.quantile(0.95).item(),
        max_abs_log_ratio=values.max().item(),
        masked_is_fraction=(values > cfg.get("outlier_log_ratio", math.log(2))).float().mean().item(),
    )
    if (
        metrics["mean_abs_log_ratio"] > cfg.get("max_mean_log_ratio", 0.05)
        or metrics["p95_abs_log_ratio"] > cfg.get("max_p95_log_ratio", 0.25)
        or metrics["masked_is_fraction"] > cfg.get("max_outlier_fraction", 0.01)
    ):
        raise RuntimeError(f"train/serve logprobs diverged, abort update: {metrics}")
    return metrics


def _norm(value):
    value = value.detach().float()
    return float(value.pow(2).sum().sqrt())


def update(model, optimizer, batch, anchor, cfg):
    """One bounded gradient accumulation window at a single behavior revision.

    Policy objective and anchor replay are both token-normalized across a shared active
    token denominator. ``anchor_token_share`` (default 0.25) targets that share of loss
    gradient mass without depending on anchor row length or count.
    """
    if len(batch) != cfg["groups"] or not any(g[0].task.is_restraint() for g in batch):
        raise ValueError("incomplete batch")
    for group in batch:
        if len(group) != cfg["k"] or any(t.task != group[0].task or t.task.split != "train" for t in group):
            raise ValueError("invalid training group")

    trajectories = [t for group in batch for t in group]
    reasons = failure_counts(trajectories)
    masked_failures = sum(not t.valid_for_loss for t in trajectories)
    valid = [t for t in trajectories if t.valid_for_loss and any(t.mask)]
    replay = cfg.get("return_routed_experts", False)
    if cfg.get("grad_checkpointing", True) and (replay or any(t.routed_experts for t in valid)):
        raise ValueError("disable gradient checkpointing for R3 routing replay")
    active_tokens_total = sum(sum(t.mask_for_loss()) for t in valid)
    if active_tokens_total <= 0:
        raise ValueError("no valid action tokens after failure masking")

    low = cfg.get("low", cfg.get("clip_low", 0.20))
    high = cfg.get("high", cfg.get("clip_high", 0.28))
    algorithm = cfg.get("algorithm", "dr_grpo")
    beta = cfg.get("beta", 0.0)
    threshold = cfg.get("outlier_log_ratio", math.log(2))
    context = cfg.get("context", cfg.get("context_length", 8192))

    alpha = float(cfg.get("anchor_token_share", DEFAULT_ANCHOR_TOKEN_SHARE))
    if not 0.0 <= alpha < 1.0:
        raise ValueError("anchor_token_share must be in [0, 1)")

    mode = cfg.get("advantage_mode", "grpo")
    if mode not in ("grpo", "gigpo"):
        raise ValueError("unknown advantage mode")
    optimizer.zero_grad(set_to_none=True)
    stats, deltas = [], []
    prepared = []
    masked_outliers_total = 0
    for group in batch:
        active = [t for t in group if t.valid_for_loss and any(t.mask)]
        credit = (
            token_advantages(active, cfg.get("gigpo_step_weight", 0.5))
            if mode == "gigpo"
            else advantages([x.reward for x in active])
        )
        for t, adv in zip(active, credit, strict=True):
            mask = t.mask_for_loss()
            routes = trace_routes(t) if replay or t.routed_experts else None
            ref = reference_score(model, t, routes) if beta else None
            lp = score(model, t.ids, t.prompt_len, mask, routes)
            behavior = torch.tensor(t.logprobs, device=lp.device, dtype=lp.dtype)
            active_mask = torch.as_tensor(mask, device=lp.device).bool()
            delta = (lp.detach() - behavior).abs()
            deltas.append(delta[active_mask].cpu())
            keep = delta <= threshold
            masked_i = int((active_mask & ~keep).sum().item())
            if not bool((active_mask & keep).any()):
                masked_outliers_total += masked_i
                continue
            masked_outliers_total += masked_i
            prepared.append((t, adv, mask, routes, ref, lp, masked_i))
    denominator = active_tokens_total - masked_outliers_total
    if denominator <= 0:
        raise ValueError("no valid action tokens after outlier masking")
    policy_denominator = denominator / (1.0 - alpha) if alpha else denominator
    for t, adv, mask, routes, ref, lp, masked_i in prepared:
        loss, metrics = policy_loss(
            lp,
            t.logprobs,
            mask,
            adv,
            reference=ref,
            outlier_log_ratio=threshold,
            # policy_loss subtracts this trajectory's masked tokens; adding them
            # back here yields the shared batch denominator excluding all
            # outlier-masked tokens exactly once.
            denominator=policy_denominator + masked_i,
            algorithm=algorithm,
            low=low,
            high=high,
            beta=beta,
        )
        loss.backward()
        stats.append(metrics)

    parity = check_parity(deltas, cfg)
    params = [p for p in model.parameters() if p.requires_grad]
    policy_grad_norm = float(math.sqrt(sum(_norm(p.grad) ** 2 for p in params if p.grad is not None)))
    policy_gradients = [None if p.grad is None else p.grad.detach().clone() for p in params]

    anchors = [anchor] if isinstance(anchor, dict) else list(anchor)
    if not anchors:
        raise ValueError("empty anchor batch")
    anchor_sum = None
    anchor_tokens = 0
    for row in anchors:
        if not isinstance(row, dict):
            raise ValueError("invalid anchor row")
        prompt_ids = row.get("prompt_ids")
        answer_ids = row.get("completion_ids")
        if (
            not isinstance(prompt_ids, (list, tuple))
            or not isinstance(answer_ids, (list, tuple))
            or not prompt_ids
            or not answer_ids
            or any(type(i) is not int or i < 0 for i in list(prompt_ids) + list(answer_ids))
        ):
            raise ValueError("anchor row must contain nonempty valid token ids")
        Task("general", row["seed"], 1, row["split"])
        if row["split"] != "train":
            raise ValueError("only train anchors")
        if len(prompt_ids) + len(answer_ids) > context:
            raise ValueError("anchor exceeds context")
        answer_lp = score(model, list(prompt_ids) + list(answer_ids), len(prompt_ids), [1] * len(answer_ids))
        row_sum = (-answer_lp).sum()
        anchor_sum = row_sum if anchor_sum is None else anchor_sum + row_sum
        anchor_tokens += len(answer_ids)
    if anchor_sum is None or anchor_tokens <= 0:
        raise ValueError("empty anchor batch")
    anchor_loss = alpha * anchor_sum / anchor_tokens if alpha else anchor_sum * 0.0
    anchor_loss.backward()

    anchor_sq = 0.0
    for p, old in zip(params, policy_gradients, strict=True):
        if p.grad is None:
            continue
        delta = p.grad.detach().float()
        if old is not None:
            delta = delta - old.float()
        anchor_sq += float(delta.pow(2).sum().item())
    anchor_grad_norm = math.sqrt(anchor_sq)
    grad = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    optimizer.step()
    return dict(
        grad_norm=float(grad),
        policy_grad_norm=policy_grad_norm,
        anchor_grad_norm=anchor_grad_norm,
        denominator=denominator,
        policy_tokens=denominator,
        policy_loss_denominator=policy_denominator,
        masked_outliers=masked_outliers_total,
        active_action_tokens=active_tokens_total,
        anchor_tokens=anchor_tokens,
        anchor_rows=len(anchors),
        anchor_token_share_target=alpha,
        anchor_token_share_actual=anchor_tokens / (anchor_tokens + denominator),
        anchor_ce=(anchor_sum / anchor_tokens).item(),
        masked_failures=masked_failures,
        failure_reasons=reasons,
        trajectories=stats,
        **parity,
    )


def enable_gradient_checkpointing(model):
    """Enable non-reentrant gradient checkpointing for long multi-turn learner contexts."""
    if not hasattr(model, "gradient_checkpointing_enable"):
        raise ValueError("model does not support gradient checkpointing")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def learner(profile, path, device, cfg, init_adapter=None):
    import transformers
    from peft import LoraConfig, get_peft_model

    if (Path(path) / "modeling_lfm3.py").exists():
        base = transformers.AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            trust_remote_code=True,
            dtype=torch.bfloat16,
            device_map={"": device},
            use_kernels=False,
        )
        if type(base).__name__ != profile["class"]:
            raise ValueError(f"loaded {type(base).__name__}, expected {profile['class']}")
    else:
        base = getattr(transformers, profile["class"]).from_pretrained(
            path, local_files_only=True, dtype=torch.bfloat16, device_map={"": device}, use_kernels=False
        )
    if cfg.get("grad_checkpointing", True):
        enable_gradient_checkpointing(base)
    targets = [
        n
        for n, m in base.named_modules()
        if re.fullmatch(profile["targets"], n) and isinstance(m, torch.nn.Linear)
    ]
    if not targets:
        raise ValueError("no qualified attention projections")
    rank = cfg["rank"]
    if init_adapter:
        from peft import PeftModel

        policy = PeftModel.from_pretrained(base, str(init_adapter), is_trainable=True, local_files_only=True)
        if cfg.get("beta"):
            policy.load_adapter(str(init_adapter), "sft_reference", is_trainable=False, local_files_only=True)
            policy.set_adapter("default")
    else:
        policy = get_peft_model(
            base, LoraConfig(r=rank, lora_alpha=rank, lora_dropout=0.0, target_modules=targets, bias="none")
        )
    if cfg.get("grad_checkpointing", True) and hasattr(policy, "enable_input_require_grads"):
        policy.enable_input_require_grads()
    policy.train()
    for module in policy.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    params = [p for n, p in policy.named_parameters() if p.requires_grad]
    if not params or (not init_adapter and len(params) != 2 * len(targets)):
        raise ValueError("unexpected adapter parameters")
    print(json.dumps({"targets": targets}))
    return policy, torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.0)


async def run(args):
    from transformers import AutoTokenizer

    raw_cfg = yaml.safe_load(args.config.read_text())
    cfg = resolve_config(raw_cfg, args.model)
    cfg["advantage_mode"] = getattr(args, "advantage_mode", "grpo")
    cfg["gigpo_step_weight"] = getattr(args, "gigpo_step_weight", 0.5)
    if hasattr(args, "grad_checkpointing"):
        cfg["grad_checkpointing"] = args.grad_checkpointing
    disk_sync = cfg.get("sync") == "update_weights_from_disk"
    if cfg.get("return_routed_experts") and cfg.get("grad_checkpointing", True):
        raise ValueError("disable gradient checkpointing for R3 routing replay")
    if disk_sync and not os.getenv("SGLANG_ADMIN_API_KEY"):
        raise ValueError("disk updates require SGLANG_ADMIN_API_KEY")
    if cfg.get("sync") == "merge_export":
        raise ValueError("Inkling2 needs merged-weight export, SGLang LoRA hot-load is unsupported")
    if args.lr is not None:
        cfg["lr"] = args.lr
    profile = cfg
    curriculum = Curriculum(
        cfg["families"], cfg["start_seed"] if args.start_seed is None else args.start_seed, cfg["window"]
    )
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    if getattr(args, "chat_template", None):
        tokenizer.chat_template = args.chat_template.read_text()
    model, optimizer = learner(profile, args.checkpoint, args.device, cfg, args.init_adapter)
    steps = args.steps if args.steps is not None else int(cfg.get("steps_max_first_block", 1))
    if steps < 1:
        raise ValueError("steps must be positive")
    anchors_per_step = int(cfg.get("anchor_batch_size", 4))
    if anchors_per_step < 1:
        raise ValueError("anchor_batch_size must be positive")
    async with httpx.AsyncClient(timeout=240, trust_env=False) as http:
        client = RolloutClient(
            http,
            tokenizer,
            args.env_url or cfg["env_url"],
            args.engine_url or cfg["engine_url"],
            workers=profile["workers"],
            model=cfg.get("served_model", args.model),
            protocol_mode=args.protocol_mode,
            record_turns=cfg["advantage_mode"] == "gigpo",
            return_routed_experts=cfg.get("return_routed_experts", False),
            tool_call_parser=cfg.get("tool_call_parser", "qwen3_coder"),
            max_tokens=profile["max_tokens"],
            max_turns=profile["max_turns"],
            context=profile["context"],
            strict_version_check=cfg.get("strict_version_check", True),
        )
        previous_export = None
        if disk_sync:
            from .inkling_export import merge_export

            # The runner boots SGLang directly from the merged sft0 checkpoint.
            client.weight_version = "sft0" if args.init_adapter else "ink-base"
        elif args.init_adapter:
            await client.load_adapter("sft0", args.init_adapter.resolve())
        with args.anchors.open() as anchors:
            for i in range(1, steps + 1):
                anchor_batch = []
                for _ in range(anchors_per_step):
                    line = anchors.readline()
                    if not line.strip():
                        raise ValueError("empty or exhausted anchor batch")
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("invalid anchor row")
                    anchor_batch.append(row)
                out = args.output.resolve() / f"step-{i:06}"
                out.mkdir(parents=True, exist_ok=False)
                batch = await client.batch(curriculum, cfg["groups"], cfg["k"], cfg["max_rounds"])
                if not batch:
                    print(json.dumps({"step": i, "skipped": "mixed_group_refill_exhausted"}), flush=True)
                    break
                metrics = update(model, optimizer, batch, anchor_batch, cfg)
                if cfg["advantage_mode"] == "gigpo":
                    metrics.update(advantage_mode="gigpo", gigpo_step_weight=cfg["gigpo_step_weight"])
                model.save_pretrained(out, selected_adapters=["default"])
                metrics.update(
                    step=i,
                    next_seed=curriculum.next_seed,
                    tiers=dict(curriculum.tiers),
                    adapter=client.adapter,
                    weight_version=next(t.version for g in batch for t in g if t.valid_for_loss),
                    pass_at_k={
                        f"{f}/t{t}/{'healthy' if r else 'repair'}": curriculum.pass_at_k(f, t, r)
                        for f, t, r in curriculum.history
                    },
                )
                (out / "metrics.json").write_text(json.dumps(metrics, allow_nan=False))
                print(json.dumps(metrics), flush=True)
                if disk_sync:
                    staged = RL_EXPORTS / out.name
                    merge_export(args.checkpoint, out, staged)
                    await client.update_weights_from_disk(staged, out.name)
                    if previous_export is not None:
                        shutil.rmtree(previous_export)
                    previous_export = staged
                elif i < steps:
                    # Unique names prevent stale adapter/cache selection. Dedicated server only.
                    name = f"{out.parent.name}-{out.name}"
                    await client.load_adapter(name, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--model", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--chat-template", type=Path, help="Serving Jinja override")
    parser.add_argument("--init-adapter", type=Path, help="SFT LoRA on a path shared with SGLang")
    parser.add_argument("--lr", type=float)
    parser.add_argument("--advantage-mode", choices=["grpo", "gigpo"], default="grpo")
    parser.add_argument("--gigpo-step-weight", type=float, default=0.5)
    parser.add_argument("--protocol-mode", choices=["pi_bash", "legacy_json"], default="pi_bash")
    parser.add_argument("--anchors", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--engine-url")
    parser.add_argument("--env-url")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--start-seed", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument(
        "--no-grad-ckpt",
        dest="grad_checkpointing",
        action="store_false",
        default=argparse.SUPPRESS,
        help="disable non-reentrant gradient checkpointing in the learner",
    )
    args = parser.parse_args()
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    if not 0 <= args.gigpo_step_weight <= 1:
        parser.error("--gigpo-step-weight must be in [0, 1]")
    asyncio.run(run(args))
