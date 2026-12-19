"""Public HTTP shapes, masking, optimizer behavior and contamination boundaries."""

import asyncio
import json
import math
import re
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import torch
import yaml

from . import native, preflight_sglang_lora as preflight
from .chat import parse_turn
from .preflight_mock import MockServer
from . import slime_adapter as hooks
from .async_grpo_engine import (
    FAILURE_REASONS,
    PolicyVersionError,
    RolloutClient,
    TokenStreamError,
    Trajectory,
    advantages,
    attempt_seed,
    failure_counts,
    policy_loss,
)
from .curriculum import Curriculum, Task, mixed
from .native import CONFIG, enable_gradient_checkpointing, resolve_config, score, update
from . import sft_coldstart as sft


@pytest.mark.parametrize(
    "seed,split",
    [
        (9999, "dev"),
        (100000, "dev"),
        (99999, "train"),
        (False, "train"),
        (100000.0, "train"),
        (100000, "eval"),
    ],
)
def test_seed_firewall(seed, split):
    with pytest.raises(ValueError):
        Task("f", seed, 1, split)


def test_dev_excluded():
    c = Curriculum(["f"])
    for seed in (10000, 99999):
        with pytest.raises(ValueError):
            c.record(Task("f", seed, 1, "dev"), [0, 1])
    assert c.pass_at_k("f", 1) is None


def test_true_restraint_and_fresh_seeds():
    from core.registry import discover_envs

    envs = discover_envs()

    c = Curriculum(list(envs)[:2], 100001)
    seen = set()
    for _ in range(10):
        first, *rest = c.batch(4)
        assert first.is_restraint() and not any(t.is_restraint() for t in rest)
        for t in (first, *rest):
            assert envs[t.env_family].generate(t.seed, t.tier).expect_no_mutation == t.is_restraint()
            assert t.seed not in seen
            seen.add(t.seed)


def test_curriculum():
    c = Curriculum(["f"], window=4)
    for r in ([0, 0], [1, 1], [0, 1], [1, 0]):
        assert c.record(c.draw(False), r) == (min(r) != max(r))
    assert c.pass_at_k("f", 1) == 0.75 and c.tiers["f"] == 1
    assert c.record(c.draw(False), [1, 0])
    assert c.tiers["f"] == 2
    assert not c.record(c.draw(False), [0, 0])
    assert c.tiers["f"] == 1
    assert c.pass_at_k("f", 2) == 0


@pytest.mark.parametrize("r", [[0, 0], [1, 1], [0.5, 0.5]])
def test_group_filter(r):
    assert not mixed(r)
    assert not hooks.keep_mixed(None, [SimpleNamespace(reward=x) for x in r])
    with pytest.raises(ValueError):
        advantages(r)


def test_centering():
    assert advantages([0, 0, 0, 1]).tolist() == [-0.25, -0.25, -0.25, 0.75]
    with pytest.raises(ValueError):
        mixed([0, float("nan")])


@pytest.mark.parametrize("algorithm", ["dr_grpo", "dapo", "cispo"])
def test_mask_and_constant_token_weight(algorithm):
    for n in (1, 3):
        x = torch.tensor([-1.0] * n + [float("nan")], requires_grad=True)
        loss, d = policy_loss(x, x, [1] * n + [0], 0.75, algorithm=algorithm, denominator=8)
        loss.backward()
        assert x.grad.tolist() == [-0.75 / 8] * n + [0.0]
        assert d["tokens"] == n and d["ratio_mean"] == 1 and d["kl"] == 0


def test_cispo_retains_score_gradient_and_ppo_clips():
    for algo, expected in (("dapo", [0.0, 0.0]), ("cispo", [-1.28, -1.28])):
        x = torch.tensor([-1.0, -1.0], requires_grad=True)
        loss, d = policy_loss(x, [-2.0, -2.0], [1, 1], 1, algorithm=algo, denominator=1)
        loss.backward()
        assert x.grad.tolist() == pytest.approx(expected)
        assert d["clipped_fraction"] == 1
        assert d["ratio_mean"] == pytest.approx(math.e)
    x = torch.tensor([-2.0, -2.0], requires_grad=True)
    loss, _ = policy_loss(x, [-1.0, -1.0], [1, 1], -1, algorithm="dapo", denominator=1)
    loss.backward()
    assert x.grad.tolist() == [0.0, 0.0]


def test_reference_and_failure_paths():
    x = torch.tensor([-1.0, -2.0], requires_grad=True)
    loss, d = policy_loss(x, x, [1, 0], 0, beta=0.2, reference=[-2.0, -8.0], denominator=1)
    assert loss.item() == pytest.approx(0.2 / math.e)
    assert d["kl"] == pytest.approx(1 / math.e)
    loss.backward()
    assert x.grad[0] > 0 and x.grad[1] == 0
    for mask in ([1], [2, 1], [0, 0]):
        with pytest.raises(ValueError):
            policy_loss(x, x, mask, 1, denominator=1)
    with pytest.raises(ValueError):
        policy_loss(x, x, [1, 0], 1, denominator=1, beta=0.2)


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        assert "private" not in str(messages) and "repair" in str(messages)
        return [9, 8]

    def encode(self, text, **kwargs):
        assert "private" not in text and "file contents" in text
        return [3, 4, 5]

    def decode(self, ids, skip_special_tokens):
        if not skip_special_tokens:
            return str(ids)
        return json.dumps(
            {
                "name": "submit" if ids[0] == 6 else "bash",
                "arguments": {} if ids[0] == 6 else {"command": "pwd"},
            }
        )


class Server:
    def __init__(self, fail=None):
        self.fail, self.inputs, self.closed, self.active = fail, [], [], set()
        self.count = self.peak = 0

    async def __call__(self, request):
        path = request.url.path
        body = json.loads(request.content)
        if path == "/episodes/reset":
            assert body.pop("mode") == "legacy_json"
            assert body.keys() == {"env_family", "seed", "tier"}
            self.count += 1
            key = str(self.count)
            self.active.add(key)
            self.peak = max(self.peak, len(self.active))
            await asyncio.sleep(0)
            result = dict(episode_id=key, observation="repair", tools=[], metadata="private")
        elif path == "/generate":
            assert body["return_logprob"] and request.url.host == "engine"
            self.inputs.append(body["input_ids"])
            ids = [1, 2] if len(body["input_ids"]) == 2 else [6]
            rows = [[-i / 10, i, None] for i in ids]
            if self.fail == "logprob":
                rows.pop()
            version = str(ids[0]) if self.fail == "stale" else "v1"
            spans = [
                {"version": version, "start": 0, "end": len(body["input_ids"]) + len(ids)}
            ]
            if self.fail == "spans":
                spans = [
                    {"version": "v0", "start": 0, "end": 1},
                    {"version": version, "start": 1, "end": len(body["input_ids"]) + len(ids)},
                ]
            meta = dict(
                output_token_logprobs=rows,
                finish_reason={"type": "length" if self.fail == "length" else "stop"},
                completion_tokens=len(ids),
                weight_version=version,
                weight_versions=spans,
            )
            if self.fail == "noversion":
                meta.pop("weight_version")
            if self.fail == "nospans":
                meta.pop("weight_versions")
            result = dict(meta_info=meta, output_ids=ids)
            if self.fail == "nooutputids":
                result.pop("output_ids")
            if self.fail == "nocompletion":
                meta.pop("completion_tokens")
        elif path.endswith("/step"):
            if self.fail == "step":
                return httpx.Response(503)
            done = body["action"]["name"] == "submit"
            result = dict(
                observation="file contents",
                info={"secret": "private"},
                reward=int(done),
                terminated=done,
                truncated=False,
            )
        elif path.endswith("/close"):
            key = path.split("/")[2]
            self.closed.append(key)
            self.active.remove(key)
            result = {}
        else:
            raise AssertionError(path)
        return httpx.Response(200, json=result)


async def collect(server):
    async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as http:
        client = RolloutClient(http, Tokenizer(), "http://env", "http://engine", protocol_mode="legacy_json", workers=2)
        return await asyncio.gather(*(client.episode(Task("f", 100000 + i, 1)) for i in range(4)))


def test_concurrent_tito():
    server = Server()
    for t in asyncio.run(collect(server)):
        assert t.ids == [9, 8, 1, 2, 3, 4, 5, 6]
        assert t.mask == [1, 1, 0, 0, 0, 1]
        assert t.logprobs == [-0.1, -0.2, 0.0, 0.0, 0.0, -0.6]
        assert t.reward == 1 and not t.truncated
    assert server.inputs.count([9, 8, 1, 2, 3, 4, 5]) == 4
    assert server.peak == 2 and len(server.closed) == 4 and not server.active


@pytest.mark.parametrize(
    "fail,error",
    [
        ("step", httpx.HTTPStatusError),
        ("logprob", ValueError),
        ("stale", RuntimeError),
        ("spans", RuntimeError),
        ("noversion", PolicyVersionError),
        ("nospans", PolicyVersionError),
        ("nooutputids", TokenStreamError),
        ("nocompletion", TokenStreamError),
    ],
)
def test_cleanup_on_failure(fail, error):
    server = Server(fail)

    async def attempt():
        async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as http:
            await RolloutClient(http, Tokenizer(), "http://env", "http://engine", protocol_mode="legacy_json").episode(
                Task("f", 100000, 1)
            )

    with pytest.raises(error):
        asyncio.run(attempt())
    assert server.closed == ["1"]


def test_non_strict_version_check_allows_missing_spans():
    server = Server("nospans")

    async def attempt(strict):
        async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as http:
            return await RolloutClient(
                http, Tokenizer(), "http://env", "http://engine", protocol_mode="legacy_json", strict_version_check=strict
            ).episode(Task("f", 100000, 1))

    with pytest.raises(PolicyVersionError):
        asyncio.run(attempt(True))
    trace = asyncio.run(attempt(False))
    assert trace.reward == 1 and trace.version == "v1"


def test_strict_token_stream_and_version_fail_closed():
    for fail in ("noversion", "nospans"):
        server = Server(fail)
        with pytest.raises(PolicyVersionError):
            async def run_batch():
                async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as http:
                    await RolloutClient(http, Tokenizer(), "http://env", "http://engine", protocol_mode="legacy_json").episode(
                        Task("f", 100000, 1)
                    )
            asyncio.run(run_batch())
    for fail in ("nooutputids", "nocompletion", "logprob"):
        server = Server(fail)
        with pytest.raises(TokenStreamError):
            async def run_batch():
                async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as http:
                    await RolloutClient(http, Tokenizer(), "http://env", "http://engine", protocol_mode="legacy_json").episode(
                        Task("f", 100000, 1)
                    )
            asyncio.run(run_batch())
    assert RolloutClient(None, None, "", "").strict_version_check is True


def test_truncated_generation():
    traces = asyncio.run(collect(Server("length")))
    assert all(t.reward == 0 and t.truncated for t in traces)
    assert all(t.failure_reason == "truncated" and not t.valid_for_loss for t in traces)
    assert all(t.mask_for_loss() == [0] * len(t.mask) for t in traces)


def test_slime(monkeypatch):
    server = Server()
    cls = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: cls(transport=httpx.MockTransport(server), **kw))
    monkeypatch.setenv("OMARCHY_ENV_URL", "http://env")
    args = SimpleNamespace(
        protocol_mode="legacy_json", tokenizer=Tokenizer(), sglang_router_ip="engine", sglang_router_port=80, rollout_max_context_len=128
    )
    sample = SimpleNamespace(
        metadata=vars(Curriculum(["f"]).draw(False)).copy(),
        response_length=0,
        Status=SimpleNamespace(COMPLETED="done", TRUNCATED="cut"),
    )
    sample = asyncio.run(hooks.generate_episode(args, sample, {"max_new_tokens": 8}))
    assert sample.status == "done" and sample.response_length == 6
    assert sample.rollout_log_probs == [-0.1, -0.2, 0.0, 0.0, 0.0, -0.6] and sample.loss_mask == [
        1,
        1,
        0,
        0,
        0,
        1,
    ]
    assert asyncio.run(hooks.compute_reward(args, sample)) == 1 and server.closed == ["1"]
    with pytest.raises(RuntimeError):
        hooks.require_restraint(args, [[sample]])


def test_refill_and_bound(monkeypatch):
    c = Curriculum(["f"])
    client = RolloutClient(None, None, "", "")
    calls = {}

    async def episode(task, sampling=None):
        calls[task.seed] = calls.get(task.seed, 0) + 1
        return SimpleNamespace(
            task=task, version="v1", valid_for_loss=True, reward=int(len(calls) > 2 and calls[task.seed] == 1)
        )

    monkeypatch.setattr(client, "episode", episode)
    # Refill exhaustion cleanly skips the update instead of crashing the trainer.
    assert asyncio.run(client.batch(c, 2, 2, 1)) is None
    calls.clear()
    groups = asyncio.run(client.batch(c, 2, 2, 2))
    assert len(calls) == 4 and all(v == 2 for v in calls.values())
    assert [g[0].task.is_restraint() for g in groups] == [True, False]


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(8, 8))

    @contextmanager
    def disable_adapter(self):
        yield

    def forward(self, input_ids, use_cache, logits_to_keep):
        return SimpleNamespace(logits=self.weight[input_ids[:, logits_to_keep]])


def test_real_cpu_step():
    model = Tiny()
    cfg = yaml.safe_load(CONFIG.read_text())
    for item in cfg["models"].values():
        re.compile(item["targets"])
    cfg.update(groups=2, k=2, max_tokens=2)
    batch = [
        [
            Trajectory(task, [1, i, 4, 6], 1, [1, 0, 1], [-math.log(8), 0.0, -math.log(8)], float(i == 2))
            for i in (2, 3)
        ]
        for task in Curriculum(["f"]).batch(2)
    ]
    anchor = dict(prompt_ids=[7], completion_ids=[5], seed=200000, split="train")
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    info = update(model, opt, batch, anchor, cfg)
    assert info["grad_norm"] > 0 and model.weight[1, 2] > 0 and model.weight[1, 3] < 0
    assert model.weight[7, 5] > 0 and not model.weight[2:4].any()
    assert score(model, [1, 2, 4, 6], 1, [1, 0, 1])[1] == 0
    with pytest.raises(ValueError):
        update(model, opt, batch, dict(anchor, split="dev", seed=10000), cfg)


def check_lfm3():
    """Additional CPU qualification in omarchy-train:trl120 (Transformers 5.26)."""
    import tempfile
    from transformers import Lfm3Config, Lfm3ForCausalLM
    from .native import learner

    torch.manual_seed(7)
    tiny = Lfm3Config(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        num_hidden_layers=3,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        max_position_embeddings=128,
    )
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg.update(groups=2, k=2, max_tokens=2)
    with tempfile.TemporaryDirectory() as path:
        Lfm3ForCausalLM(tiny).save_pretrained(path)
        model, opt = learner(cfg["models"]["LFM3-1.7B"], path, "cpu", cfg)
        batch = [
            [Trajectory(task, [1, i, 4, 6], 1, [1, 0, 1], reward=float(i == 2)) for i in (2, 3)]
            for task in Curriculum(["f"]).batch(2)
        ]
        with torch.no_grad():
            for g in batch:
                for t in g:
                    t.logprobs = score(model, t.ids, t.prompt_len, t.mask).tolist()
        anchor = dict(prompt_ids=[7], completion_ids=[5], seed=200000, split="train")
        info = update(model, opt, batch, anchor, cfg)
        assert info["grad_norm"] > 0 and all(m["ratio_mean"] == 1 for m in info["trajectories"])
        print("Tiny LFM3 CPU LoRA update, grad norm", info["grad_norm"])


def test_http_gym():
    """Run the actual FastAPI routes, firewall and terminal verifier with a CPU double."""
    from core.server import create_app
    from core.types import TaskInstance, VerifyResult

    class Pool:
        def __init__(self):
            self.released = False

        def acquire(self, timeout):
            return SimpleNamespace(
                prepare=lambda *a: None,
                exec=lambda *a, **kw: (0, "file contents", ""),
                verify_omarchy_integrity=lambda: True,
            )

        def release(self, runner):
            self.released = True

        def close(self):
            pass

    pool = Pool()
    server = MockServer()
    gen = SimpleNamespace(
        supported_tiers=(1,),
        generate=lambda s, t: TaskInstance("f", s, t, f"f:t{t}:s{s}", "repair fixture 8349"),
        verify=lambda task, box: VerifyResult(task.task_id, 1.0, True, diagnostics="private"),
    )
    app = create_app(registry={"f": gen}, pool=pool)

    async def run():
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                mounts={"http://engine": httpx.MockTransport(server.handle)},
            ) as http,
        ):
            trace = await RolloutClient(http, server, "http://env", "http://engine").episode(
                Task("f", 100000, 1)
            )
            assert trace.reward == 1 and pool.released
            assert trace.mask == [1,1,0,0,1,1]
            assert (await http.get("http://env/health")).json()["episodes"] == 0
            with pytest.raises(httpx.HTTPStatusError) as err:
                await RolloutClient(http, server, "http://env", "http://engine").episode(
                    Task("f", 10000, 1, "dev")
                )
            assert err.value.response.status_code == 422

    asyncio.run(run())


def test_cancel_closes_sandbox():
    async def run():
        server = Server()
        started = asyncio.Event()

        async def handler(request):
            if request.url.path == "/generate":
                started.set()
                await asyncio.Future()
            return await server(request)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = RolloutClient(http, Tokenizer(), "http://env", "http://engine", protocol_mode="legacy_json")
            job = asyncio.create_task(client.episode(Task("f", 100000, 1)))
            await asyncio.wait_for(started.wait(), timeout=2)
            job.cancel()
            with pytest.raises(asyncio.CancelledError):
                await job
            assert server.closed == ["1"] and not server.active

    asyncio.run(run())


def test_abort_before_step_on_divergence():
    model = Tiny()
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg.update(groups=2, k=2)
    batch = [
        [Trajectory(task, [1, i], 1, [1], [-math.log(8)], float(i == 2)) for i in (2, 3)]
        for task in Curriculum(["f"]).batch(2)
    ]
    batch[-1][-1].logprobs = [-6.0]
    anchor = dict(prompt_ids=[7], completion_ids=[5], seed=200000, split="train")
    with pytest.raises(RuntimeError, match="diverged"):
        update(model, torch.optim.SGD(model.parameters(), lr=0.1), batch, anchor, cfg)
    assert not model.weight.any()


def test_cispo_low_and_high_clamping():
    x = torch.tensor([-math.log(2)], requires_grad=True)  # ratio 0.5, below low clip
    loss, d = policy_loss(x, [0.0], [1], 1, algorithm="cispo", low=0.2, high=0.28, denominator=1)
    loss.backward()
    # CISPO uses an upper-only clamp; 0.5 is not clipped by the surrogate.
    assert x.grad.tolist() == pytest.approx([-0.5])
    assert d["clipped_fraction"] == 0 and d["ratio_mean"] == pytest.approx(0.5)
    x = torch.tensor([-math.log(2)], requires_grad=True)
    loss, _ = policy_loss(x, [0.0], [1], 1, algorithm="dapo", low=0.2, high=0.28, denominator=1)
    loss.backward()
    assert x.grad.tolist() == pytest.approx([-0.5])


def _batch_for_update(cfg):
    return [
        [
            Trajectory(
                task,
                [1, i, 4, 6],
                1,
                [1, 0, 1],
                [-math.log(8), 0.0, -math.log(8)],
                float(i == 2),
            )
            for i in (2, 3)
        ]
        for task in Curriculum(["f"]).batch(cfg["groups"])
    ]


def test_unified_token_denominator_across_algorithms():
    raw = yaml.safe_load(CONFIG.read_text())
    weights = {}
    for algorithm in ("dr_grpo", "dapo", "cispo"):
        cfg = resolve_config(raw, "LFM3-1.7B")
        cfg.update(groups=2, k=2, algorithm=algorithm, beta=0.0)
        model = Tiny()
        torch.manual_seed(3)
        with torch.no_grad():
            model.weight.normal_(0, 0.2)
        batch = []
        for task in Curriculum(["f"]).batch(cfg["groups"]):
            row = []
            for i in (2, 3):
                ids = [1, i, 4, 6]
                mask = [1, 0, 1]
                lp = score(model, ids, 1, mask).tolist()
                row.append(Trajectory(task, ids, 1, mask, lp, float(i == 2)))
            batch.append(row)
        anchor = dict(prompt_ids=[7], completion_ids=[5], seed=200000, split="train")
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        info = update(model, opt, batch, anchor, cfg)
        assert info["denominator"] == 8 == info["policy_tokens"]
        assert info["policy_grad_norm"] > 0 and info["anchor_grad_norm"] > 0
        assert info["failure_reasons"]["ok"] == 4 and info["masked_failures"] == 0
        weights[algorithm] = model.weight.detach().clone()
    assert torch.allclose(weights["dr_grpo"], weights["dapo"], atol=1e-6)
    assert torch.allclose(weights["dr_grpo"], weights["cispo"], atol=1e-6)


def test_failed_episode_masked_and_counted_separately():
    raw = yaml.safe_load(CONFIG.read_text())
    cfg = resolve_config(raw, "LFM3-1.7B")
    cfg.update(groups=2, k=2, algorithm="cispo")
    anchor = dict(prompt_ids=[7], completion_ids=[5], seed=200000, split="train")
    model = Tiny()
    batch = _batch_for_update(cfg)
    update(model, torch.optim.SGD(model.parameters(), lr=0.1), batch, anchor, cfg)
    for group in batch:
        group.append(Trajectory(group[0].task, [], 0, failure_reason="timeout"))
    other = Tiny()
    info = update(other, torch.optim.SGD(other.parameters(), lr=0.1), batch, anchor, dict(cfg,k=3))
    assert info["masked_failures"] == info["failure_reasons"]["timeout"] == 2
    assert info["denominator"] == 8
    assert torch.equal(model.weight, other.weight)
    batch[0][1].fail("truncated")
    with pytest.raises(ValueError):
        update(other, torch.optim.SGD(other.parameters(), lr=0.1), batch, anchor, dict(cfg,k=3))


def test_failure_classification_and_counts():
    task = Task("f", 100000, 1)
    trace = Trajectory(task, [9], 0, failure_reason="ok")
    trace.append([1], [-0.1])
    malformed = Trajectory(task, [9], 0)
    malformed.append([1], [-0.1])
    malformed.fail("malformed", "bad json")
    version = Trajectory(task, [9], 0)
    version.append([1], [-0.1])
    version.fail("version_mismatch")
    timeout = Trajectory(task, [], 0, failure_reason="timeout")
    transport = Trajectory(task, [], 0, failure_reason="transport_error")
    counts = failure_counts([trace, malformed, version, timeout, transport])
    assert set(counts) == set(FAILURE_REASONS)
    assert {k:v for k,v in counts.items() if v} == {"ok": 1, "timeout": 1, "transport_error": 1,
                      "malformed": 1, "version_mismatch": 1}
    assert trace.valid_for_loss and malformed.valid_for_loss
    assert trace.mask_for_loss() == [1]
    assert malformed.mask_for_loss() == [1]
    assert version.mask_for_loss() == [0]
    assert timeout.mask_for_loss() == [] and transport.mask_for_loss() == []


def test_batch_converts_timeout_and_transport_failures():
    client = RolloutClient(None, Tokenizer(), "", "")
    task = Task("f", 100000, 1)

    async def timeout_episode(task_arg, sampling=None):
        raise asyncio.TimeoutError()

    async def transport_episode(task_arg, sampling=None):
        raise httpx.ConnectError("engine down")

    async def version_episode(task_arg, sampling=None):
        trace = Trajectory(task_arg, [9], 0)
        trace.append([1], [-0.1])
        raise PolicyVersionError("policy changed within generation", trace)

    client.episode = timeout_episode
    trace = asyncio.run(client._attempt(task, {"sampling_seed": attempt_seed(task.seed, 0)}))
    assert trace.failure_reason == "timeout" and not trace.valid_for_loss and trace.reward == 0

    client.episode = transport_episode
    trace = asyncio.run(client._attempt(task, {"sampling_seed": attempt_seed(task.seed, 0)}))
    assert trace.failure_reason == "transport_error" and not trace.valid_for_loss

    client.episode = version_episode
    trace = asyncio.run(client._attempt(task, {"sampling_seed": attempt_seed(task.seed, 0)}))
    assert trace.failure_reason == "version_mismatch"
    assert trace.mask_for_loss() == [0] and trace.version is None


def test_malformed_action_tagged_still_trainable():
    server = Server()
    original = Tokenizer.decode
    Tokenizer.decode = lambda self, ids, skip_special_tokens: "not json"
    try:
        traces = asyncio.run(collect(server))
    finally:
        Tokenizer.decode = original
    assert all(t.reward == 0 for t in traces)
    assert all(t.failure_reason == "malformed" and t.valid_for_loss for t in traces)
    assert all(t.mask_for_loss() == t.mask for t in traces)


def test_deterministic_per_attempt_sampling_seeds():
    assert attempt_seed(100000, 0) == attempt_seed(100000, 0)
    assert len({attempt_seed(100000, i) for i in range(8)}) == 8
    assert attempt_seed(100000, 0) != attempt_seed(100001, 0)
    with pytest.raises(ValueError):
        attempt_seed(100000, -1)

    c = Curriculum(["f"])
    client = RolloutClient(None, Tokenizer(), "", "")
    seen = {}
    counts = {}

    async def episode(task, sampling=None):
        counts[task.seed] = counts.get(task.seed, 0) + 1
        attempt = counts[task.seed] - 1
        seen.setdefault(task.seed, []).append(sampling["sampling_seed"])
        return SimpleNamespace(task=task, version="v1", valid_for_loss=True, reward=float(attempt % 2))

    client.episode = episode
    groups = asyncio.run(client.batch(c, 2, 4, 1))
    assert len(groups) == 2
    for seed, seeds in seen.items():
        assert len(seeds) == 4
        assert sorted(seeds) == sorted(attempt_seed(seed, i) for i in range(4))


def test_anchor_batch_token_normalization_and_grad_norms():
    raw = yaml.safe_load(CONFIG.read_text())
    cfg25 = resolve_config(raw, "LFM3-1.7B")
    cfg25.update(groups=2, k=2)
    model = Tiny()
    torch.manual_seed(11)
    with torch.no_grad():
        model.weight.normal_(0, 0.5)
    batch = []
    for task in Curriculum(["f"]).batch(cfg25["groups"]):
        row = []
        for i in (2, 3):
            ids = [1, i, 4, 6]
            mask = [1, 0, 1]
            lp = score(model, ids, 1, mask).tolist()
            row.append(Trajectory(task, ids, 1, mask, lp, float(i == 2)))
        batch.append(row)
    anchors = [
        dict(prompt_ids=[7], completion_ids=[5], seed=200000, split="train"),
        dict(prompt_ids=[3], completion_ids=[2, 4], seed=200001, split="train"),
    ]
    expected_sum = 0.0
    expected_tokens = 0
    with torch.no_grad():
        for row in anchors:
            lp = score(model, row["prompt_ids"] + row["completion_ids"], len(row["prompt_ids"]),
                       [1] * len(row["completion_ids"]))
            expected_sum += (-lp).sum().item()
            expected_tokens += len(row["completion_ids"])
    expected_ce = expected_sum / expected_tokens
    info25 = update(model, torch.optim.SGD(model.parameters(), lr=0.01), batch, anchors, cfg25)
    assert info25["anchor_rows"] == 2 and info25["anchor_tokens"] == expected_tokens == 3
    assert info25["anchor_ce"] == pytest.approx(expected_ce, rel=1e-5)
    assert info25["anchor_token_share_target"] == pytest.approx(0.25)
    assert info25["policy_grad_norm"] > 0 and info25["anchor_grad_norm"] > 0
    assert info25["anchor_token_share_actual"] == pytest.approx(
        info25["anchor_tokens"] / (info25["anchor_tokens"] + info25["policy_tokens"])
    )
    for bad in ([], [dict(prompt_ids=[], completion_ids=[5], seed=200000, split="train")],
                [dict(prompt_ids=[7], completion_ids=[], seed=200000, split="train")],
                [dict(prompt_ids=[7], completion_ids=[5], seed=10000, split="dev")]):
        with pytest.raises(ValueError):
            update(model, torch.optim.SGD(model.parameters(), lr=0.01), batch, bad, cfg25)


def test_anchor_token_share_scales_policy_and_anchor_gradients():
    raw = yaml.safe_load(CONFIG.read_text())
    norms = {}
    for alpha in (0.25, 0.5):
        cfg = resolve_config(raw, "LFM3-1.7B")
        cfg.update(groups=2, k=2, anchor_token_share=alpha)
        model = Tiny()
        torch.manual_seed(5)
        with torch.no_grad():
            model.weight.normal_(0, 0.2)
        batch = []
        for task in Curriculum(["f"]).batch(cfg["groups"]):
            row = []
            for i in (2, 3):
                ids = [1, i, 4, 6]
                mask = [1, 0, 1]
                lp = score(model, ids, 1, mask).tolist()
                row.append(Trajectory(task, ids, 1, mask, lp, float(i == 2)))
            batch.append(row)
        anchor = dict(prompt_ids=[7], completion_ids=[5], seed=200000, split="train")
        norms[alpha] = update(model, torch.optim.SGD(model.parameters(), lr=0.01), batch, anchor, cfg)
    assert norms[0.5]["anchor_grad_norm"] == pytest.approx(2 * norms[0.25]["anchor_grad_norm"], rel=1e-5)
    assert norms[0.5]["policy_grad_norm"] == pytest.approx(norms[0.25]["policy_grad_norm"] * 0.5 / 0.75, rel=1e-5)


def test_gradient_checkpointing_hook_enabled_by_default_and_configurable(monkeypatch):
    import sys
    import types

    calls = []

    class FakeAttention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(4, 4, bias=False)
            self.v_proj = torch.nn.Linear(4, 4, bias=False)

    class FakeLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = FakeAttention()

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([FakeLayer(), FakeLayer()])

        def gradient_checkpointing_enable(self, **kwargs):
            calls.append(kwargs)

        @classmethod
        def from_pretrained(cls, path, **kwargs):
            return cls()

    class FakePolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.params = torch.nn.ParameterList(
                [torch.nn.Parameter(torch.zeros(1)) for _ in range(8)]
            )

        def eval(self):
            return self

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.Lfm3ForCausalLM = FakeModel
    fake_peft = types.ModuleType("peft")
    fake_peft.LoraConfig = lambda **kwargs: kwargs
    fake_peft.get_peft_model = lambda base, config: FakePolicy()
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)

    from .native import learner

    raw = yaml.safe_load(CONFIG.read_text())
    cfg = resolve_config(raw, "LFM3-1.7B")
    learner(cfg, Path("/tmp/fake"), "cpu", cfg)
    assert calls == [{"gradient_checkpointing_kwargs": {"use_reentrant": False}}]
    calls.clear()
    cfg["grad_checkpointing"] = False
    learner(cfg, Path("/tmp/fake"), "cpu", cfg)
    assert calls == []

    class Hook:
        def __init__(self):
            self.kwargs = None

        def gradient_checkpointing_enable(self, **kwargs):
            self.kwargs = kwargs

    hook = Hook()
    enable_gradient_checkpointing(hook)
    assert hook.kwargs == {"gradient_checkpointing_kwargs": {"use_reentrant": False}}


def test_sft_tokenizer_masks_only_assistant_and_preserves_stop():
    tokenizer = SFTTokenizer()
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "fix it"},
        {"role": "assistant", "tool_calls": [
            {"id": "c0", "type": "function",
             "function": {"name": "bash", "arguments": "{\"command\":\"ls\"}"}}
        ]},
        {"role": "tool", "tool_call_id": "c0", "content": "exit 0"},
        {"role": "assistant", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "submit", "arguments": "{}"}}
        ]},
    ]
    ids, labels, count = sft.tokenize_messages(tokenizer, messages)
    assert len(ids) == len(labels) and count == sum(x != -100 for x in labels)
    supervised = {i for i, label in enumerate(labels) if label != -100}
    assert supervised and all(labels[i] == ids[i] for i in supervised)
    blocks = tokenizer.blocks(sft.project_messages(messages))
    masked_positions = []
    cursor = 0
    for role, block in blocks:
        if role != "assistant":
            masked_positions.extend(range(cursor, cursor + len(block)))
        cursor += len(block)
    assert all(labels[i] == -100 for i in masked_positions)
    assert tokenizer.role_code("assistant") in {labels[i] for i in supervised}
    assert ids[-1] == tokenizer.eos_token_id or labels[-1] != -100
    with pytest.raises(ValueError):
        sft.tokenize_messages(tokenizer, [{"role": "user", "content": "only masked"}])
    truncated_ids, truncated_labels, _ = sft.tokenize_messages(tokenizer, messages, max_length=len(ids) - 1)
    assert len(truncated_ids) == len(truncated_labels) == len(ids) - 1


def test_sft_exact_mix_weighting_and_empty_bucket_rejection():
    assert sft.mix_counts(20) == {"repair": 6, "recovery": 5,
                                  "restraint_no_write": 4, "general_anchor": 5}
    assert sft.MIX_PRESETS["opus55"] == {"repair": 0.30, "recovery": 0.25,
                                         "restraint_no_write": 0.20, "general_anchor": 0.25}
    assert sft.DEFAULT_MIX == sft.MIX_PRESETS["opus55"]
    assert sum(sft.mix_counts(37).values()) == 37
    with pytest.raises(ValueError):
        sft.normalize_mix({"repair": 1.0})
    with pytest.raises(ValueError):
        sft.mix_counts(0)

    def row(bucket, idx):
        return {"bucket": bucket, "input_ids": [idx], "labels": [idx]}

    trajs = [
        row("repair", 1), row("recovery", 2), row("restraint_no_write", 3)
    ]
    anchors = [row("general_anchor", 4)]
    order = sft.build_mix_index(trajs, anchors, 20, seed=7)
    counts = {}
    for item in order:
        counts[item["bucket"]] = counts.get(item["bucket"], 0) + 1
    assert counts == {"repair": 6, "recovery": 5,
                      "restraint_no_write": 4, "general_anchor": 5}
    assert len(order) == 20
    with pytest.raises(ValueError):
        sft.build_mix_index(trajs[:2], anchors, 20)


class ToyLM(torch.nn.Module):
    def __init__(self, vocab=128, dim=8):
        super().__init__()
        self.vocab = vocab
        self.emb = torch.nn.Embedding(vocab, dim)
        self.q_proj = torch.nn.Linear(dim, dim, bias=False)
        self.v_proj = torch.nn.Linear(dim, dim, bias=False)
        self.lm_head = torch.nn.Linear(dim, vocab, bias=False)
        self.grad_ckpt_calls = []

    def gradient_checkpointing_enable(self, **kwargs):
        self.grad_ckpt_calls.append(kwargs)

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        h = self.emb(input_ids)
        h = self.q_proj(h) + self.v_proj(h)
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, self.vocab), labels.reshape(-1), ignore_index=-100
            )
        return SimpleNamespace(loss=loss, logits=logits)


def test_sft_cpu_peft_training_step_and_adapter_save(tmp_path):
    tokenizer = SFTTokenizer()
    raw_trajs = [
        {"behavior": "repair", "env_family": "f", "task_id": f"sft:{bucket}",
         "messages": [
             {"role": "user", "content": f"{bucket} prompt"},
             {"role": "assistant", "content": f"{bucket} action fixed"},
         ]}
        for bucket in ("repair", "recovery", "restraint")
    ]
    raw_trajs[1]["behavior"] = "recovery"
    raw_trajs[2]["behavior"] = "restraint"
    raw_trajs[2]["expect_no_mutation"] = True
    raw_anchors = [{"seed": 600000, "split": "train", "category": "python_trace",
                    "prompt": "what is 1+1", "completion": "2"}]
    trajectories = [
        sft.tokenize_trajectory_row(tokenizer, row, max_length=64) for row in raw_trajs
    ]
    anchors = [sft.tokenize_anchor_row(tokenizer, row, max_length=64) for row in raw_anchors]
    assert {row["bucket"] for row in trajectories} == {"repair", "recovery", "restraint_no_write"}
    batch = sft.prepare_batch(trajectories[:2], pad_token_id=tokenizer.pad_token_id, max_length=64)
    assert batch["labels"].shape == batch["input_ids"].shape == batch["attention_mask"].shape
    assert (batch["labels"] == -100).any() and (batch["labels"] != -100).any()
    assert batch["attention_mask"].max().item() == 1

    base = ToyLM()
    policy = sft.build_lora_model(
        base, rank=2, alpha=2, target_modules=["q_proj", "v_proj"], gradient_checkpointing=True
    )
    assert base.grad_ckpt_calls == [{"gradient_checkpointing_kwargs": {"use_reentrant": False}}]
    initial = {n: p.detach().clone() for n, p in policy.named_parameters() if p.requires_grad}
    assert initial
    stats = sft.train_sft(
        policy, trajectories, anchors, batch_size=2, epochs=1, batch_per_epoch=2,
        max_length=64, lr=0.05, seed=0, pad_token_id=tokenizer.pad_token_id,
    )
    assert stats["steps"] == 2 and stats["batch_counts"] == {
        "repair": 1, "recovery": 1, "restraint_no_write": 1, "general_anchor": 1
    }
    assert all(math.isfinite(h["loss"]) and h["supervised_tokens"] > 0 for h in stats["history"])
    trained = {n: p.detach() for n, p in policy.named_parameters() if n in initial}
    assert any(not torch.equal(initial[n], trained[n]) for n in initial)
    policy.save_pretrained(tmp_path)
    assert (tmp_path / "adapter_config.json").exists()
    config = json.loads((tmp_path / "adapter_config.json").read_text())
    assert config["r"] == 2 and config["lora_alpha"] == 2


def test_config_all_families_and_pilot_alignment():
    cfg = yaml.safe_load(CONFIG.read_text())
    from core.registry import discover_envs

    assert cfg["lr_sweep"] == [5e-7, 2e-6, 5e-6]
    assert len(cfg["families"]) >= 50
    assert len(cfg["families"]) == len(set(cfg["families"])) == len(discover_envs())
    assert set(cfg["families"]) == set(discover_envs())
    assert {"optional_tool_migration", "inline_code_shield",
            "editor_file_return", "redacted_spotlight"} <= set(cfg["families"])
    assert cfg["max_turns"] == 24
    assert cfg["max_action_tokens_total"] == 4096
    assert cfg["context_length"] == 16384
    assert cfg["k"] == 8
    assert cfg["strict_version_check"] is True and cfg["grad_checkpointing"] is True
    assert cfg["anchor_token_share"] == pytest.approx(0.25)
    assert cfg["anchor_batch_size"] >= 1
    c = Curriculum(cfg["families"])
    assert not c.draw(False).is_restraint()

    lfm = resolve_config(cfg, "LFM3-1.7B")
    assert (lfm["algorithm"], lfm["low"], lfm["high"], lfm["beta"]) == ("cispo", 0.20, 0.28, 0.04)
    assert lfm["lr"] == pytest.approx(5e-7) and lfm["rank"] == 8 and lfm["workers"] == 16
    assert lfm["max_p95_log_ratio"] == pytest.approx(0.25) and lfm["steps_max_first_block"] == 32
    ink = resolve_config(cfg, "Inkling-2-Mini")
    assert (ink["algorithm"], ink["low"], ink["high"], ink["beta"]) == ("dapo", 0.20, 0.28, 0.04)
    assert ink["lr"] == pytest.approx(7.5e-7) and ink["workers"] == 8 and ink["steps_max_first_block"] == 32
    qwen = resolve_config(cfg, "Qwen4-35B-A3B")
    assert (qwen["algorithm"], qwen["low"], qwen["high"], qwen["beta"]) == ("cispo", 0.20, 0.20, 0.02)
    assert qwen["lr"] == pytest.approx(2.5e-7) and qwen["workers"] == 4
    assert qwen["max_p95_log_ratio"] == pytest.approx(0.20) and qwen["steps_max_first_block"] == 24
    for model in ("LFM3-1.7B", "Inkling-2-Mini", "Qwen4-35B-A3B"):
        assert re.compile(cfg["models"][model]["targets"])
        assert model in cfg["models"]


def test_slime_sampling_params_allowlist_and_temperature():
    clean = hooks.sanitize_sampling_params({
        "max_new_tokens": 8,
        "temperature": 0.2,
        "top_p": 0.5,
        "sampling_seed": 3,
        "unknown_key": "drop",
    })
    assert clean == {"max_new_tokens": 8, "temperature": 1.0, "top_p": 0.5, "sampling_seed": 3}
    clean_default = hooks.sanitize_sampling_params({"max_new_tokens": 4})
    assert clean_default["temperature"] == 1.0 and clean_default["top_p"] == 1.0
    for bad in ({}, {"max_new_tokens": 0}, {"max_new_tokens": True},
                {"max_new_tokens": 4, "sampling_seed": "x"}):
        with pytest.raises(ValueError):
            hooks.sanitize_sampling_params(bad)


class SFTTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    ROLES = {"system": 10, "user": 11, "assistant": 12, "tool": 13}

    def role_code(self, role):
        return self.ROLES[role]

    def _content_ids(self, text):
        return [30 + (ord(ch) % 25) for ch in text]

    def blocks(self, messages):
        result = []
        for message in messages:
            role = message["role"]
            block = [self.ROLES[role]]
            if role == "assistant":
                for call in message.get("tool_calls", []):
                    block.append(20)
                    block.extend(self._content_ids(json.dumps(call, sort_keys=True)))
                if message.get("content"):
                    block.extend(self._content_ids(message["content"]))
                block.append(self.eos_token_id)
            else:
                block.extend(self._content_ids(message.get("content", "")))
            result.append((role, block))
        return result

    def apply_chat_template(self, messages, **kwargs):
        ids = []
        for _, block in self.blocks(messages):
            ids.extend(block)
        return ids


def test_pi_parsing_preserves_bash_and_ignores_reasoning():
    xml = "<tool_call>\n<function=bash>\n<parameter=command>\necho '<a>&'\nls\n</parameter>\n</function>\n</tool_call>"
    text, calls = parse_turn("<think>" + xml + "</think>checking" + 2 * xml + "<|im_end|>", "qwen3_coder", 2)
    assert text == "checking" and len(calls) == 2 and calls[0]["id"] != calls[1]["id"]
    assert calls[0]["function"] == {"name": "bash", "arguments": {"command": "echo '<a>&'\nls"}}
    ink = 'bash<|content_invoke_tool_json|>{"name":"bash","args":{"command":"ls"}}<|end_message|>'
    text, calls = parse_turn(
        "<|content_thinking|>hidden<|end_message|><|message_model|>" + ink + "<|content_model_end_sampling|>",
        "inkling2",
        0,
    )
    assert text == "" and calls[0]["function"]["arguments"] == {"command": "ls"}
    assert parse_turn("<|content_text|>Done<|end_message|><|content_model_end_sampling|>", "inkling2", 1) == (
        "Done",
        [],
    )
    assert parse_turn("plan</think>nothing to change<|im_end|>", "qwen3_coder", 1) == (
        "nothing to change",
        [],
    )
    with pytest.raises(ValueError):
        parse_turn(xml[:-5], "qwen3_coder", 0)


@pytest.mark.parametrize(
    "reason", ["token_stream_error", "abort", "invalid_reward", "nan", "close_error", "protocol_error"]
)
def test_pi_failed_attempt_isolated(reason):
    server = MockServer()

    async def handler(request):
        path = request.url.path
        body = json.loads(request.content)
        reply = await server.handle(request)
        result = reply.json()
        if path == "/generate" and len(body["input_ids"]) > 2:
            if reason == "token_stream_error":
                result["output_ids"].pop()
            elif reason == "abort":
                result["meta_info"]["finish_reason"] = {"type": "abort"}
        elif path.endswith("/turn") and result["done"]:
            if reason in ("invalid_reward", "nan"):
                result["reward"] = 1.5 if reason == "invalid_reward" else float("nan")
            elif reason == "protocol_error":
                del result["termination"]
        elif path.endswith("/close") and reason == "close_error":
            raise RuntimeError("close failed")
        return httpx.Response(200, content=json.dumps(result))

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = RolloutClient(http, server, "http://env", "http://engine")
            return await client._attempt(Task("f", 100000, 1), {})

    trace = asyncio.run(run())
    assert trace.failure_reason == ("invalid_reward" if reason == "nan" else reason)
    assert not trace.valid_for_loss and not any(trace.mask_for_loss())
    if reason == "token_stream_error":
        assert any(trace.mask)


def test_partial_group_does_not_demote_or_invent_mixed():
    c = Curriculum(["f"])
    c.tiers["f"] = 2
    for rewards in ([None] * 8, [0, None], [0, 0, None], [1, None]):
        assert not c.record(c.draw(False), rewards)
        assert c.pass_at_k("f", 2) is None and c.tiers["f"] == 2
    assert not c.record(c.draw(False), [1] * 7 + [None])
    assert c.record(c.draw(False), [1, 0, None])
    assert c.pass_at_k("f", 2) == 1


def test_sft_canonicalization_no_mutation_and_invalid_arguments():
    fn = {"name": "bash", "arguments": '{"command":"pwd"}'}
    messages = [dict(role="assistant", tool_calls=[dict(id="a", function=fn)])]
    projected = sft.project_messages(messages)
    assert projected[0]["tool_calls"][0]["function"]["arguments"] == {"command": "pwd"}
    assert isinstance(fn["arguments"], str)
    assert sft.project_messages(projected) == projected
    for bad in ("null", "[]", "{", None):
        fn["arguments"] = bad
        with pytest.raises(ValueError):
            sft.project_messages(messages)


def test_log_ratio_tail_mask_and_batch_gate():
    lp = torch.tensor([-1.0, -1.0], requires_grad=True)
    loss, _ = policy_loss(lp, [-2.0, -1.0], [1, 1], 1, denominator=2, outlier_log_ratio=math.log(2))
    loss.backward()
    # Outlier-masked tokens are excluded from the denominator, so the kept
    # token receives the full trajectory share (1.0) rather than 0.5.
    assert lp.grad.tolist() == [0, -1.0]
    stats = native.check_parity([torch.tensor([0.3, 1.0] + [0.0] * 198)], {})
    assert stats["p95_abs_log_ratio"] == 0 and stats["masked_is_fraction"] == pytest.approx(0.005)
    with pytest.raises(RuntimeError):
        native.check_parity(
            [torch.tensor([0.3, 1.0] + [0.0] * 198)],
            {"outlier_log_ratio": 0.2, "max_outlier_fraction": 0.005},
        )


def test_sft_adapter_sync_before_sampling_and_after_step(monkeypatch, tmp_path):
    import transformers

    cfg = yaml.safe_load(CONFIG.read_text())
    cfg.update(groups=2, k=2, anchor_batch_size=1)
    config = tmp_path / "cfg.yaml"
    config.write_text(yaml.safe_dump(cfg))
    anchors = tmp_path / "anchors"
    anchors.write_text("{}\n{}\n")
    events = []
    init = tmp_path / "sft"
    args = SimpleNamespace(
        model="LFM3-1.7B",
        config=config,
        init_adapter=init,
        lr=None,
        start_seed=None,
        checkpoint=tmp_path,
        device="cpu",
        steps=2,
        env_url=None,
        engine_url=None,
        protocol_mode="pi_bash",
        anchors=anchors,
        output=tmp_path / "rl",
    )
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: None)

    def learner(*a):
        assert a[-1] == init
        return SimpleNamespace(save_pretrained=lambda path, selected_adapters: None), None

    monkeypatch.setattr(native, "learner", learner)
    monkeypatch.setattr(native, "update", lambda *a: {})

    async def post(self, url, body):
        events.append((url.split("/")[-1], body))
        return {"success": True}

    async def batch(self, *a):
        events.append(("sample", self.adapter))
        return [[Trajectory(Task("f", 100000, 1), [], 0, version=self.adapter)]]

    monkeypatch.setattr(RolloutClient, "post", post)
    monkeypatch.setattr(RolloutClient, "batch", batch)
    asyncio.run(native.run(args))
    assert [op for op, _ in events] == [
        "load_lora_adapter",
        "update_weight_version",
        "sample",
        "load_lora_adapter",
        "update_weight_version",
        "unload_lora_adapter",
        "sample",
    ]
    assert events[0][1]["lora_path"] == str(init.resolve())
    for i, name in [(0, "sft0"), (3, "rl-step-000001")]:
        assert events[i][1]["lora_name"] == name
        assert events[i + 1][1] == {"new_version": name, "abort_all_requests": False}
    assert events[2][1] == "sft0" and events[-1][1] == "rl-step-000001"


def test_frozen_sft_policy_reference_and_training(monkeypatch, tmp_path):
    import transformers

    class Base(ToyLM):
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            base = cls()
            base.load_state_dict(initial)
            return base.eval()

        def forward(self, input_ids, logits_to_keep, use_cache):
            return super().forward(input_ids[:, logits_to_keep])

    initial = Base().state_dict()
    trained = sft.build_lora_model(Base.from_pretrained(), target_modules=["q_proj", "v_proj"], rank=2)
    with torch.no_grad():
        for name, param in trained.named_parameters():
            if "lora_B" in name:
                param.normal_(0, 0.2)
    trained.save_pretrained(tmp_path)
    monkeypatch.setattr(transformers, "TinyTestBase", Base, raising=False)
    cfg = {"class": "TinyTestBase", "targets": "[qv]_proj", "rank": 2, "beta": 0.04, "lr": 0.1}
    policy, opt = native.learner(cfg, tmp_path, "cpu", cfg, tmp_path)
    assert policy.training and policy.get_base_model().training
    t = Trajectory(Task("f", 100000, 1), [1, 2, 3], 1, [1, 1])

    def lp():
        return score(policy, t.ids, 1, t.mask)

    frozen = native.reference_score(policy, t)
    assert not frozen.requires_grad and torch.equal(frozen, lp())
    with policy.disable_adapter():
        assert not torch.equal(frozen, lp())
    (-lp().sum()).backward()
    opt.step()
    assert torch.equal(frozen, native.reference_score(policy, t)) and not torch.equal(frozen, lp())
    assert all(not p.requires_grad for n, p in policy.named_parameters() if "sft_reference" in n)


def test_canary_mock(tmp_path):
    path = tmp_path / "proof.json"
    preflight.main(["--mock", "--output", str(path)])
    report = json.loads(path.read_text())
    assert report["mock"] and report["passed"] and report["restored_version"] == "default"
    checks = report["checks"]
    assert checks["A0"] == {"S1": 20, "S2": 20} and checks["A1"]["samples"] == 32
    assert checks["A2a"]["max_abs_logp_delta"] <= 0.05 and checks["A2b"]["traces"] == 64
    assert checks["A3"]["shift"]["mean"] >= 0.05 and checks["A4"]["retry_status"] == 400


@pytest.mark.parametrize("fault,stage", [("span", "A1"), ("noop", "A3"), ("leak", "A4")])
def test_canary_fails_closed(monkeypatch, tmp_path, fault, stage):
    original = MockServer.handle

    async def broken(self, request):
        reply = await original(self, request)
        if request.url.path != "/generate" or reply.status_code != 200:
            return reply
        body = json.loads(request.content)
        data = reply.json()
        meta = data["meta_info"]
        if fault == "span":
            meta["weight_versions"][0]["version"] = "stale"
        if fault == "noop" and "lora_path" in body:
            for row in meta.get("input_token_logprobs", [])[1:]:
                row[0] = -math.log(4)
        if fault == "leak" and self.loaded and "lora_path" not in body:
            for row in meta.get("input_token_logprobs", [])[1:]:
                row[0] = -2.0
        return httpx.Response(200, json=data)

    monkeypatch.setattr(MockServer, "handle", broken)
    path = tmp_path / "proof.json"
    with pytest.raises((ValueError, PolicyVersionError)):
        preflight.main(["--mock", "--output", str(path)])
    report = json.loads(path.read_text())
    assert not report["passed"] and report["stage"] == stage
    if stage != "A1":
        assert report["restored_version"] == "default"


def test_pi_restraint_natural_stop_and_stale_adapter():
    server = MockServer()
    turns = []

    async def handler(request):
        body = json.loads(request.content)
        if request.url.path == "/episodes/reset":
            assert body["mode"] == "pi_bash"
        elif request.url.path == "/generate":
            assert body["lora_path"] == "sft0"
            assert body["sampling_params"]["temperature"] == 1
        elif request.url.path.endswith("/turn"):
            turns.append(body)
        return await server.handle(request)

    async def run():
        server.decode = lambda *a, **k: "assessment</think>No changes needed.<|im_end|>"
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = RolloutClient(http, server, "http://env", "http://engine")
            await client.load_adapter("sft0", "/adapters/sft0")
            task = Curriculum(["f"]).draw(True)
            t = await client._attempt(task, {})
            assert t.reward == 1 and t.version == "sft0"
            server.version = "stale"
            t = await client._attempt(task, {})
            assert t.failure_reason == "version_mismatch" and not t.valid_for_loss

    asyncio.run(run())
    assert turns == [dict(assistant_text="No changes needed.", tool_calls=[], finish_reason="stop")]


def test_version_failure_unloads_unpublished_adapter():
    server = MockServer()

    async def handler(request):
        if request.url.path == "/update_weight_version":
            return httpx.Response(400)
        return await server.handle(request)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = RolloutClient(http, server, "http://env", "http://engine")
            with pytest.raises(httpx.HTTPStatusError):
                await client.load_adapter("sft0", "/adapters/sft0")
            assert client.adapter is server.loaded is None

    asyncio.run(run())
