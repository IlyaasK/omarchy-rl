"""Step A on an already isolated GPU 0 server. Never starts or stops containers.

python -m trainer.preflight_sglang_lora --mock --output evidence.json
Live: add --checkpoint PATH --adapters DIR (mounted at /adapters in SGLang)
instead of --mock. Use the external guarded swap window. Mount the HF hub's
shared blobs directory too if snapshot symlinks traverse the repository root.
"""

import argparse
import asyncio
import json
import math
from itertools import zip_longest
from pathlib import Path

import httpx
import torch
import yaml

from core.protocol import EVAL_CWD, SYSTEM_PREAMBLES, pi_eval_tools
from .async_grpo_engine import SAMPLING, RolloutClient, Trajectory, attempt_seed
from .chat import render
from .curriculum import Task
from .native import CONFIG, learner, resolve_config, score

CANARY = "canary-0001"
SEED = 391
GPU0 = "027833ad-5ef0-fd50-7c56-5c87f05645fd"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_prompt(label, server, learner_ids):
    for i, (actual, expected) in enumerate(zip_longest(server, learner_ids, fillvalue="end")):
        if actual != expected:
            raise ValueError(
                f"{label} prompt mismatch at token {i}: server={actual} learner={expected} "
                f"(lengths {len(server)}/{len(learner_ids)})"
            )


def summary(deltas):
    d = torch.tensor(deltas, dtype=torch.float64).abs()
    require(d.numel() and torch.isfinite(d).all(), "empty or nonfinite deltas")
    return dict(
        tokens=d.numel(),
        mean=float(d.mean()),
        p95=float(d.quantile(0.95)),
        p99=float(d.quantile(0.99)),
        max_abs_logp_delta=float(d.max()),
        outliers=float((d > math.log(2)).double().mean()),
    )


def difference(left, right):
    return [a - b for a, b in zip(left, right, strict=True)]


async def generate(client, ids, seed, version=None, *, greedy=False, adapter=None, start=None):
    params = dict(SAMPLING, sampling_seed=seed, max_new_tokens=64 if start is None else 1)
    if greedy:
        params["temperature"] = 0.0
    body = dict(input_ids=ids, sampling_params=params, return_logprob=True, stream=False)
    if adapter:
        body["lora_path"] = adapter
    if start is not None:
        body["logprob_start_len"] = start - 1
    reply = await client.post(client.engine + "/generate", body)
    trace = Trajectory(Task("fixture", 100000, 1), list(ids), len(ids), version=version)
    client.consume(trace, reply, params)
    meta = reply["meta_info"]
    reason = meta["finish_reason"]
    require(reason["type"] in ("stop", "length"), "invalid finish")
    if reason["type"] == "stop":
        require(reason["matched"] == client.tokenizer.eos_token_id == trace.ids[-1], "wrong stop")
    cursor = 0
    for span in meta["weight_versions"]:
        require(span["start"] == cursor < span["end"], "gap in weight versions")
        cursor = span["end"]
    require(cursor == len(trace.mask), "incomplete version spans")
    if start is None:
        return trace
    rows = meta["input_token_logprobs"][-(len(ids) - start) :]
    require([r[1] for r in rows] == ids[start:], "rescore token mismatch")
    require(all(math.isfinite(r[0]) and r[0] <= 0 for r in rows), "invalid prefill logprobs")
    return [r[0] for r in rows]


async def rescore(client, trace, version, adapter=None):
    return await generate(client, trace.ids, SEED, version, start=trace.prompt_len, adapter=adapter)


@torch.no_grad()
def learner_delta(model, trace):
    lp = score(model, trace.ids, trace.prompt_len, trace.mask).tolist()
    return [a - b for a, b, active in zip(lp, trace.logprobs, trace.mask, strict=True) if active]


async def check(client, args, evidence, mock):
    checks = evidence["checks"]
    prompts = []
    evidence["stage"] = "A0"
    for variant in ("S1", "S2"):
        tools = pi_eval_tools(variant)
        for i in range(20):
            messages = [
                dict(
                    role="system",
                    content=SYSTEM_PREAMBLES[variant] + f"\n\n<cwd>\n{EVAL_CWD}\n</cwd>",
                ),
                dict(
                    role="user", content=f"Inspect the current directory and report whether file {i} exists."
                ),
            ]
            ids = await client.prompt_ids(messages, tools)
            check_prompt(f"{variant}/{i}", ids, render(client.tokenizer, messages, tools))
            prompts.append(ids)
    checks["A0"] = dict(S1=20, S2=20)
    print(f"[preflight] A0 OK: {json.dumps(checks['A0'])}", flush=True)
    if args.model == "Inkling-2-Mini":
        return  # Separate prompt-only window. No Inkling2 LoRA support.

    evidence["stage"] = "A1"
    samples, version = [], None
    for i in range(32):
        t = await generate(client, prompts[i], SEED + i, version)
        samples.append(t)
        version = t.version
    checks["A1"] = dict(samples=len(samples), version=version)
    print(f"[preflight] A1 OK: {json.dumps(checks['A1'])}", flush=True)

    evidence["stage"] = "A2a"
    baseline, deltas = [], []
    for t in samples:
        lp = await rescore(client, t, version)
        baseline.append(lp)
        deltas.extend(difference(lp, t.logprobs))
    checks["A2a"] = summary(deltas)
    print(f"[preflight] A2a: {json.dumps(checks['A2a'])}", flush=True)
    require(
        checks["A2a"]["mean"] <= 0.02
        and checks["A2a"]["p95"] <= 0.10
        and checks["A2a"]["p99"] <= 0.15
        and checks["A2a"]["outliers"] <= 0.01,
        "engine parity",
    )

    evidence["stage"] = "A2b"
    cfg = resolve_config(yaml.safe_load(CONFIG.read_text()), args.model)
    model = mock if mock else learner(cfg, args.checkpoint, "cuda:0", cfg)[0]
    if not mock:
        b = [p for n, p in model.named_parameters() if ".lora_B." in n]
        require(len(b) == 22 and all(not p.count_nonzero() for p in b), "expected zero q/v LoRA B")
        st_deltas = [d for s in samples[:8] for d in learner_delta(model, s)]
        checks["A2b_single_turn"] = summary(st_deltas)
        print(f"[preflight] A2b_single_turn: {json.dumps(checks['A2b_single_turn'])}", flush=True)
    deltas, count = [], 0
    attempts = 0
    reason_counts = {}
    families = cfg["families"]
    target_traces = args.a2b_traces
    batch_size = args.a2b_workers
    while count < target_traces and attempts < max(256, target_traces * 4):
        tasks = [
            Task(families[i % len(families)], 100000 + i, 1)
            for i in range(attempts, attempts + min(batch_size, target_traces - count, max(256, target_traces * 4) - attempts))
        ]
        traces = await asyncio.gather(
            *(client._attempt(t, dict(sampling_seed=attempt_seed(t.seed, 0))) for t in tasks)
        )
        attempts += len(tasks)
        for t in traces:
            reason_counts[t.failure_reason] = reason_counts.get(t.failure_reason, 0) + 1
            require(
                t.failure_reason in ("ok", "truncated", "malformed"),
                f"rollout {t.task.seed}: {t.failure_reason}",
            )
            require(t.version == version, "base policy changed")
            if 0 in t.mask and any(t.mask):
                deltas.extend(learner_delta(model, t))
                count += 1
        print(
            f"[preflight] A2b progress: count={count}/{target_traces} attempts={attempts} reasons={reason_counts}",
            flush=True,
        )
    stats = checks["A2b"] = dict(summary(deltas), traces=count, attempts=attempts, reasons=reason_counts)
    print(f"[preflight] A2b: {json.dumps(stats)}", flush=True)
    require(
        count == target_traces
        and stats["mean"] <= 0.02
        and stats["p95"] <= 0.10
        and stats["p99"] <= 0.20
        and stats["outliers"] <= 0.01,
        "learner parity",
    )

    evidence["stage"] = "A3"
    if not mock:
        out = args.adapters / CANARY
        out.mkdir(parents=True, exist_ok=False)
        with torch.no_grad():
            for p in b:
                p.normal_(0, 0.10)
        model.save_pretrained(out)
    await client.load_adapter(CANARY, args.server_adapters / CANARY)
    try:
        shifts, errors = [], []
        for ids in prompts[:8]:
            base = await generate(client, ids, SEED, CANARY, greedy=True)
            canary = await generate(client, ids, SEED, CANARY, greedy=True, adapter=CANARY)
            # Compare identical tokens even when the greedy paths diverge.
            shifts.extend(difference(await rescore(client, base, CANARY, CANARY), base.logprobs))
            errors.extend(learner_delta(model, canary))
        checks["A3"] = dict(prompts=8, version=CANARY, shift=summary(shifts), learner=summary(errors))
        print(f"[preflight] A3: {json.dumps(checks['A3'])}", flush=True)
        require(checks["A3"]["shift"]["mean"] >= 0.05, "no canary effect")
        require(checks["A3"]["learner"]["mean"] <= 0.02, "canary learner mismatch")

        evidence["stage"] = "A4"
        leakage = []
        for t, lp in zip(samples, baseline, strict=True):
            leakage.extend(difference(await rescore(client, t, CANARY), lp))
        checks["A4"] = dict(loaded_base=summary(leakage))
        print(f"[preflight] A4 loaded_base: {json.dumps(checks['A4']['loaded_base'])}", flush=True)
        require(checks["A4"]["loaded_base"]["max_abs_logp_delta"] <= 0.05, "base leakage")
    finally:
        await client.adapter_request("unload_lora_adapter", lora_name=CANARY)
        client.adapter = None
        await client.set_version(version)
        evidence["restored_version"] = version
    try:
        await generate(client, prompts[0], SEED, adapter=CANARY)
    except httpx.HTTPStatusError as exc:
        checks["A4"]["retry_status"] = exc.response.status_code
        require(exc.response.status_code == 400, "unexpected unload response")
    else:
        raise ValueError("unloaded adapter still served")
    restored = await rescore(client, samples[0], version)
    checks["A4"]["restored"] = summary(difference(restored, baseline[0]))
    print(f"[preflight] A4 restored: {json.dumps(checks['A4']['restored'])} retry={checks['A4']['retry_status']}", flush=True)
    require(checks["A4"]["restored"]["max_abs_logp_delta"] <= 0.05, "rollback mismatch")


async def run(args, evidence):
    torch.manual_seed(SEED)
    mock = None
    ink = args.model == "Inkling-2-Mini"
    if args.mock:
        from .preflight_mock import MockServer

        mock = MockServer()
        tokenizer = mock
    else:
        from transformers import AutoTokenizer

        require(args.engine_url.rstrip("/") == "http://127.0.0.1:30000", "dedicated loopback server only")
        require(args.env_url.rstrip("/") == "http://127.0.0.1:8088", "dedicated environment only")
        tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
        if ink:
            tokenizer.chat_template = args.chat_template.read_text()
        else:
            require(torch.cuda.device_count() == 1, "expose GPU 0 only")
            uuid = str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")
            require(uuid == GPU0, "unexpected device for GPU 0 canary")
            evidence["device_uuid"] = uuid
        require(tokenizer.eos_token_id == (200006 if ink else 124900), "incorrect tokenizer")
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(mock.handle) if mock else None, timeout=240, trust_env=False
    ) as http:
        client = RolloutClient(
            http,
            tokenizer,
            args.env_url,
            args.engine_url,
            workers=args.a2b_workers,
            max_tokens=args.a2b_max_tokens,
            max_turns=args.a2b_max_turns,
            context=32768,
            model="inkling2-mini-rl" if ink else "lfm3-1.7b-rl",
        )
        await check(client, args, evidence, mock)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument(
        "--model",
        choices=["LFM3-1.7B", "Inkling-2-Mini"],
        default="LFM3-1.7B",
        help="Inkling only runs prompt parity (A0)",
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--chat-template", type=Path)
    parser.add_argument("--adapters", type=Path)
    parser.add_argument("--server-adapters", type=Path, default=Path("/adapters"))
    parser.add_argument("--engine-url", default="http://127.0.0.1:30000")
    parser.add_argument("--env-url", default="http://127.0.0.1:8088")
    parser.add_argument("--a2b-traces", type=int, default=64)
    parser.add_argument("--a2b-workers", type=int, default=16)
    parser.add_argument("--a2b-max-turns", type=int, default=8)
    parser.add_argument("--a2b-max-tokens", type=int, default=4096)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.mock and not (
        args.checkpoint and (args.chat_template if args.model == "Inkling-2-Mini" else args.adapters)
    ):
        parser.error("live mode requires --checkpoint and --adapters (Inkling A0 needs --chat-template)")
    evidence = dict(mock=args.mock, model=args.model, passed=False, checks={}, seed=SEED, stage="setup")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        asyncio.run(run(args, evidence))
        evidence.update(passed=True, stage="complete")
    except Exception as exc:
        evidence["error"] = str(exc)
        raise
    finally:
        args.output.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
