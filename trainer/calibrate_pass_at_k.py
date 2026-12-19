"""Step B / C3 calibration on a dedicated pi environment and fixed SGLang policy.

python -m trainer.calibrate_pass_at_k --mock --out /tmp/calib.jsonl
Live adapters must already be loaded and versioned under their --lora-path name.
"""

import argparse
import asyncio
import json
from collections import Counter
from contextvars import ContextVar
from pathlib import Path

import httpx

from core.registry import discover_envs
from .async_grpo_engine import PolicyVersionError, RolloutClient, attempt_seed
from .curriculum import Task


class CalibrationClient(RolloutClient):
    """Observe the wire without retaining full token streams for an entire batch."""

    version = None
    observation = ContextVar("observation")

    async def generate(self, trace, params):
        params["max_new_tokens"] = min(4096, params["max_new_tokens"])
        text = await super().generate(trace, params)
        obs = self.observation.get()
        obs["turns"] += 1
        obs["action_tokens"] = sum(trace.mask)
        if trace.version is not None:
            if self.version is not None and trace.version != self.version:
                raise PolicyVersionError("policy changed between attempts", trace)
            self.version = obs["version"] = trace.version
        return text

    async def post(self, url, payload):
        reply = await super().post(url, payload)
        if url.endswith("/turn") and reply.get("done"):
            obs = self.observation.get()
            obs["termination"] = reply.get("termination")
            obs["mutation"] = reply.get("unwanted_mutation")
        return reply

    async def attempt(self, task, index):
        obs = dict(turns=0, action_tokens=0)
        token = self.observation.set(obs)
        try:
            trace = await self._attempt(task, {"sampling_seed": attempt_seed(task.seed, index)})
        finally:
            self.observation.reset(token)
        # The training client converts PolicyVersionError into a masked attempt.
        if trace.failure_reason == "version_mismatch":
            raise PolicyVersionError(trace.error, trace)
        obs.update(
            valid=trace.valid_for_loss,
            success=trace.valid_for_loss and trace.reward == 1,
            reason=trace.failure_reason,
        )
        return obs


def record(task, attempts, healthy, adapter):
    valid = [a for a in attempts if a["valid"]]
    successes = sum(a["success"] for a in valid)
    # A healthy task can fail for reasons other than mutation, e.g. a wrong answer.
    mutations = [a.get("mutation") for a in valid if healthy]
    observed = [m for m in mutations if isinstance(m, bool)]
    return dict(
        env_family=task.env_family,
        tier=task.tier,
        seed=task.seed,
        expect_no_mutation=healthy,
        successes=successes,
        valid_attempts=len(valid),
        masked_attempts=len(attempts) - len(valid),
        pass_at_1=successes / len(valid) if valid else None,
        pass_at_k=int(successes > 0),
        failure_reasons=Counter(a["reason"] for a in attempts),
        turns=[a["turns"] for a in attempts],
        action_tokens=[a["action_tokens"] for a in attempts],
        terminations=[a.get("termination") or a["reason"] for a in attempts],
        lora_path=adapter,
        weight_versions=sorted({a["version"] for a in attempts if "version" in a}),
        healthy_observations=len(observed),
        false_mutations=sum(observed),
    )


def rates(rows):
    masked = sum(r["masked_attempts"] for r in rows)
    valid = sum(r["valid_attempts"] for r in rows)
    truncated = sum(int(r.get("failure_reasons", {}).get("truncated", 0)) for r in rows)
    infra = max(0, masked - truncated)
    total = valid + masked
    observations = sum(r["healthy_observations"] for r in rows)
    return dict(
        infra_masked_rate=infra / total,
        truncated_rate=truncated / total,
        total_masked_rate=masked / total,
        healthy_valid_attempts=sum(r["valid_attempts"] for r in rows if r["expect_no_mutation"]),
        healthy_observations=observations,
        healthy_false_mutation_rate=sum(r["false_mutations"] for r in rows) / observations
        if observations
        else None,
    )


def metrics(rows):
    valid = sum(r["valid_attempts"] for r in rows)
    measured = [r for r in rows if r["valid_attempts"]]
    return dict(
        pass_at_k=sum(r["pass_at_k"] for r in measured) / len(measured) if measured else None,
        pass_at_1=sum(r["successes"] for r in rows) / valid if valid else None,
        measured_seeds=len(measured),
        **rates(rows),
    )


async def batch(client, tasks, k):
    try:
        async with asyncio.TaskGroup() as group:
            jobs = [[group.create_task(client.attempt(t, i)) for i in range(k)] for t in tasks]
    except* PolicyVersionError as errors:
        raise errors.exceptions[0] from None
    return [[job.result() for job in row] for row in jobs]


async def calibrate(client, args, registry, output):
    summary = dict(
        model=args.model,
        mock=args.mock,
        lora_path=args.lora_path,
        k=args.k,
        workers=args.workers,
        max_turns=args.max_turns,
        max_tokens=args.max_tokens,
        context=args.context,
        tiers=args.tiers,
        seeds=args.seeds,
        seeds_per_family=args.seeds_per_family,
        escalate=args.escalate,
        families={},
        selected_families=[],
        zero_families=[],
        saturated_families=[],
        selected_tasks=[],
    )
    all_rows = []
    for index, name in enumerate(args.families):
        start = args.start + index * args.seeds_per_family
        tiers, family_rows = {}, []
        for tier in args.tiers:
            tasks = [Task(name, start + i, tier, "calibration") for i in range(args.seeds_per_family)]
            groups = await batch(client, tasks, args.k)
            rows = []
            for task, attempts in zip(tasks, groups, strict=True):
                healthy = registry[name].generate(task.seed, tier).expect_no_mutation
                row = record(task, attempts, healthy, args.lora_path)
                output.write(json.dumps(row, allow_nan=False) + "\n")
                rows.append(row)
                if 1 <= row["successes"] < args.k and row["valid_attempts"] >= args.k - 1:
                    summary["selected_tasks"].append(dict(env_family=name, tier=tier, seed=task.seed))
            output.flush()
            family_rows.extend(rows)
            stats = tiers[str(tier)] = metrics(rows)
            score = stats["pass_at_k"]
            print(
                f"[calibration] {index + 1}/{len(args.families)} {name} tier={tier} "
                f"pass@{args.k}={score} pass@1={stats['pass_at_1']} "
                f"infra={stats['infra_masked_rate']:.2%} trunc={stats['truncated_rate']:.2%}",
                flush=True,
            )
            if score is None or score <= args.escalate:
                break

        all_rows.extend(family_rows)
        summary["families"][name] = dict(
            tier=tier,
            tiers=tiers,
            escalated=len(tiers) > 1,
            pass_at_k=score,
            pass_at_1=stats["pass_at_1"],
            **rates(family_rows),
        )
        if tiers.get("1", {}).get("pass_at_k") == 0:
            summary["zero_families"].append(name)
        elif score is not None and 0 < score <= args.escalate:
            summary["selected_families"].append(name)
        elif tier == 2 and score is not None and score > args.escalate:
            summary["saturated_families"].append(name)

    overall = rates(all_rows)
    summary.update(
        overall_infra_masked_rate=overall["infra_masked_rate"],
        overall_truncated_rate=overall["truncated_rate"],
        overall_masked_rate=overall["total_masked_rate"],
        infra_gate_passed=overall["infra_masked_rate"] <= 0.02,
        weight_version=client.version,
        tasks=len(all_rows),
    )
    return summary


async def run(args, registry):
    ink = args.model == "Inkling-2-Mini"
    transport = None
    if args.mock:
        from .preflight_mock import MockServer

        tokenizer = MockServer()
        if args.lora_path:
            tokenizer.loaded = tokenizer.version = args.lora_path
        if ink:
            tokenizer.decode = lambda ids, **kw: (
                '<|content_invoke_tool_json|>{"name":"bash","arguments":{"command":"pwd"}}<|end_message|>'
                if ids[0] == 1
                else "<|content_text|>Done.<|end_message|>"
            )
        transport = httpx.MockTransport(tokenizer.handle)
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
        if args.chat_template:
            tokenizer.chat_template = args.chat_template.read_text()
        if tokenizer.eos_token_id != (200006 if ink else 124900):
            raise ValueError("unexpected checkpoint EOS token")

    async with httpx.AsyncClient(transport=transport, timeout=240, trust_env=False) as http:
        client = CalibrationClient(
            http,
            tokenizer,
            args.env_url,
            args.engine_url,
            workers=args.workers,
            max_turns=args.max_turns,
            max_tokens=args.max_tokens,
            context=args.context,
            adapter=args.lora_path,
            protocol_mode="pi_bash",
            model="inkling2-mini-rl" if ink else "lfm3-1.7b-rl",
            tool_call_parser="inkling2" if ink else "qwen3_coder",
        )
        with args.out.open("x") as output:
            return await calibrate(client, args, registry, output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["LFM3-1.7B", "Inkling-2-Mini"], default="LFM3-1.7B")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--chat-template", type=Path)
    parser.add_argument("--engine-url", default="http://127.0.0.1:30000")
    parser.add_argument("--env-url", default="http://127.0.0.1:8088")
    parser.add_argument("--families", default="all")
    parser.add_argument(
        "--seeds", help="START:END, exclusive end (default 900000:900224, grows with registry)"
    )
    parser.add_argument("--seeds-per-family", type=int, default=8)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--tiers", choices=["1", "2", "1,2"], default="1,2")
    parser.add_argument("--escalate", type=float, default=0.75)
    parser.add_argument("--lora-path", metavar="NAME")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--max-turns", type=int, default=40)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args(argv)
    if not args.mock and not args.checkpoint:
        parser.error("live calibration requires --checkpoint")
    if args.lora_path is not None and (not args.lora_path.strip() or args.model == "Inkling-2-Mini"):
        parser.error("--lora-path requires a loaded LFM3 adapter name")
    if min(args.k, args.seeds_per_family, args.workers, args.max_turns, args.max_tokens, args.context) < 1:
        parser.error("counts and limits must be positive")
    if not 0 <= args.escalate <= 1:
        parser.error("--escalate must lie in [0,1]")
    registry = discover_envs()
    args.families = (
        sorted(registry) if args.families == "all" else [s.strip() for s in args.families.split(",")]
    )
    if (
        not args.families
        or len(set(args.families)) != len(args.families)
        or set(args.families) - registry.keys()
    ):
        parser.error("expected unique registered families")
    args.tiers = list(map(int, args.tiers.split(",")))
    needed = len(args.families) * args.seeds_per_family
    if args.seeds is None:
        args.seeds = f"900000:{900000 + max(224, needed)}"
    try:
        args.start, end = map(int, args.seeds.split(":"))
    except ValueError:
        parser.error("expected --seeds START:END")
    if args.start < 900000 or end - args.start < needed:
        parser.error(f"--seeds must start at >= 900000 and contain at least {needed} seeds")
    args.summary = args.summary or Path(f"{args.out}.summary.json")
    if args.out.resolve() == args.summary.resolve() or args.summary.exists():
        parser.error("use a fresh, separate summary path")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    summary = asyncio.run(run(args, registry))
    with args.summary.open("x") as output:
        json.dump(summary, output, indent=2, allow_nan=False)
        output.write("\n")
    return summary


if __name__ == "__main__":
    if not main()["infra_gate_passed"]:
        raise SystemExit("infra-masked rate exceeded 2%")
