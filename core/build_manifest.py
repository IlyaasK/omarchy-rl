"""Reproducibly freeze local evaluation inputs without importing benchmark code.

Run from the gym with python -m core.build_manifest. Review the counts and pin
the printed SHA-256 in firewall.py. No reference answers or prompt text shipped.
"""

import ast
import hashlib
import json
import os
import re
import random
from collections import defaultdict
from pathlib import Path

from .firewall import MANIFEST, pack, sha


def resolve_root():
    """Resolve the provenance workspace root, falling back to the gym root."""
    configured = os.environ.get("OMARCHY_MANIFEST_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    candidates = [MANIFEST.resolve().parents[1], *MANIFEST.resolve().parents[1].parents]
    for candidate in candidates:
        if (candidate / "inkling-corpus").is_dir() or (candidate / "archive").is_dir():
            return candidate
    return MANIFEST.resolve().parents[1]


ROOT = resolve_root()
OMARCHY = "https://github.com/omacom/omarchy"
PATH = re.compile(r"(?:~/|/home/omarchy/|/usr/share/omarchy/|\.config/)[\w./@+-]+")


def build(root=ROOT):
    sources, prompts = {}, {}
    tasks = defaultdict(lambda: defaultdict(set))
    aliases, hashes, commits, urls = set(), set(), set(), set()
    reserved = set()

    def read(path):
        raw = path.read_bytes()
        sources[str(path.relative_to(root))] = hashlib.sha256(raw).hexdigest()
        return raw.decode()

    def rows(path):
        raw = read(path)
        if path.suffix == ".jsonl":
            return [json.loads(line) for line in raw.splitlines() if line.strip()]
        return json.loads(raw)

    def lineage(row):
        data = json.dumps(row)
        links = set(re.findall(r"https://github\.com/[\w.-]+/[\w.-]+", data))
        shas = set(re.findall(r"\b[a-f0-9]{40}\b", data))
        commits.update(shas)
        urls.update(links)
        return links, shas

    def add(key, prompt="", row=None, paths=()):
        record = tasks[str(key)]
        record["sources"].add(str(p.relative_to(root)))
        if row:
            links, shas = lineage(row)
            record["repositories"].update(links)
            record["commits"].update(shas)
            for field in ("editable", "paths", "fixture_files", "fix_files", "files"):
                items = row.get(field)
                if isinstance(items, (list, dict)):
                    paths = [*paths, *(v for v in items if isinstance(v, str))]
        if prompt:
            h = sha(prompt)
            record["prompts"].add(h)
            if h not in prompts:
                prompts[h] = pack(prompt)
            paths = [*paths, *PATH.findall(prompt)]
        for name in paths:
            record["targets"].add(sha(name.replace("/home/omarchy/", "").removeprefix("~/").rstrip(".")))

    def messages(key, chat):
        for msg in chat:
            if msg["role"] == "user":
                raw = msg["content"]
                if isinstance(raw, list):
                    raw = "\n".join(part["text"] for part in raw if "text" in part)
                add(key, raw)
                if raw.startswith("{"):
                    try:
                        decoded = json.loads(raw)
                    except ValueError:
                        continue
                    if isinstance(decoded, dict) and decoded.get("request"):
                        add(key, decoded["request"], decoded)

    # Traverse all suite roots, including older cohorts and reserve tasks.
    files = sorted(
        f
        for name in ("archive", "operator", "inkling-builder", "inkling-corpus", "marketplace_audit")
        for f in (root / name).rglob("*")
        if not f.is_symlink() and f.is_file()
    )
    corpus = root / "inkling-corpus"
    cases = {r["id"]: r for name in ("cases.json", "extra.json") for r in rows(corpus / name)}
    for p in [*files, root / "sybil_benchmark_audit_data.json"]:
        name = p.name
        rel = str(p.relative_to(root))
        if name in {"instruction.md", "prompt.txt", "brief.md"}:
            text = read(p)
            add(p.parent.name, text)
            if name == "instruction.md":
                add(p.parent.name, row={"spec": read(p.with_name("task.toml"))})
        elif rel == "inkling-builder/plugin-fit/retention.json":
            for i, (q, _) in enumerate(rows(p)):
                add(f"ret{i}", q)
        elif rel == "inkling-builder/plugin-fit/transfer.json":
            for key, title, prompt, *_ in rows(p):
                add(key, prompt)
                add(
                    key,
                    f'App name {key}, window title "{title}". {prompt} In addition to clickable buttons, expose IPC target {key} with apply(value: string) returning the updated displayed string, plus read() returning the current displayed text. Use a single state for both UI and IPC.',
                )
        elif p.parent.name in ("pilot", "round2") and name in {
            "tags.md",
            "pace.md",
            "shift.md",
            "inbox.md",
            "tally.md",
            "probe.md",
        }:
            text = read(p)
            add(p.stem, text)
            for appendix in ("sdk.md", "builder.md"):
                if p.with_name(appendix).exists() and p.stem != "probe":
                    add(p.stem, text + "\n" + read(p.with_name(appendix)))
        elif name == "sybil_benchmark_audit_data.json":
            audit = rows(p)
            for row in audit["v2_hard"] + audit["v1_80"]:
                add(row["slug"], row.get("instruction_md", ""), row)
        elif p.parent.name == "manifests" and name.startswith("shard_") and p.suffix == ".json":
            shard = rows(p)
            for row in shard["tasks"] if isinstance(shard, dict) else shard:
                ident = row.get("id") or row["task"]
                if "/" in ident:
                    aliases.add(ident)
                    ident = ident.split("/")[-1]
                if row.get("slug"):
                    aliases.update([ident, row["slug"]])
                    ident += "-" + row["slug"]
                add(ident, row=row)
        elif name == "manifest.json" and p.parent.parent.name == "omarchy80":
            for row in rows(p):
                aliases.add(row.get("id", row["name"]))
                repo = {
                    "omarchy": OMARCHY,
                    "local-ai": "https://github.com/0xSero/omarchy-local-ai",
                    "lacuna": "https://github.com/OldJobobo/lacuna-omarchy-plugins",
                }.get(row["repo"])
                add(row["name"], row=dict(row, repository=repo))
        elif name == "tasks.jsonl" or name in {
            "holdout.jsonl",
            "requests.jsonl",
            "prompts.jsonl",
            "valid.jsonl",
            "grpo.jsonl",
            "benchmark.jsonl",
        }:
            if name == "requests.jsonl" and p.parent.name != "desktop-lab":
                continue  # runtime telemetry, not inputs
            for row in rows(p):
                key = row.get("id") or row.get("task_id")
                text = (
                    row.get("request") or row.get("user_request") or row.get("prompt") or row.get("messages")
                )
                if isinstance(text, list):
                    messages(key, text)
                else:
                    add(key, text, row)
                if name == "benchmark.jsonl":
                    add(key, row=dict(cases[key], repository=OMARCHY))
                if row.get("provenance"):
                    lineage(row["provenance"])
        elif name in {"eval.json", "briefs.json"} or rel == "inkling-builder/workshop/extra.json":
            for kind, key, title, method, spec, *_ in rows(p):
                add(key, spec)
                brief = f"Create the {title} {kind}, id work.{key}. Expose IPC target work.{key} with method {method} taking one string. {spec}"
                if kind == "bar-widget":
                    brief += " Place it on the right, use the native Omarchy bar style, return the updated displayed text from the method, and expose label() returning the current displayed text."
                add(key, brief)
                aliases.add("work." + key)
        elif name == "requests.json" and "builder-pair" in rel:
            for row in rows(p):
                for mode in ("builder", "direct"):
                    messages(row["key"], row[mode])
        elif name == "general-requests.json":
            for key, row in rows(p).items():
                messages(key, row["messages"])
        elif name == "results.jsonl" and "inkling-corpus/" in rel:
            for row in rows(p):
                if "request_sha256" in row:
                    hashes.add(row["request_sha256"])
                    add(row["id"])
        elif name.endswith(("-probes.json", "-retention.json")) and "direct" in rel:
            for row in rows(p):
                hashes.add(row["prompt"])
        elif rel.endswith("omarchy-github-eval/inventory.json") or rel.endswith(
            "pr-localization-01/cohort.json"
        ):
            for row in rows(p):
                reserved.add(str(row["number"]))
                lineage(row)
        elif name == "pool.json" and p.parent.name == "transfer":
            for row in rows(p)["candidates"]:
                reserved.update([str(row["issue"]), str(row["pr"])])
                lineage(row)
        elif name.startswith("candidate-") and p.parent.name == "omarchy-github-eval":
            for issue, prs in rows(p)["issues"].items():
                reserved.add(issue)
                for pr in prs:
                    reserved.add(str(pr["pr"]))
                    lineage(pr)
        elif p.parent.name == "admissions" and p.suffix == ".json":
            row = rows(p)
            origin = row["origin"]
            add(row["issue"], row.get("operator_goal"), row, [origin["path"]] if "path" in origin else [])
            aliases.add(str(row["pr"]))
        elif (
            p.parent.name == "fixtures"
            and "pipeline_v2" in rel
            and name in ("request0.json", "request1.json", "plain0.json")
        ):
            messages(p.stem, rows(p)["messages"])
        elif rel in {
            "operator/lab/retention.py",
            "inkling-corpus/grpo/transfer/compare.py",
            "inkling-corpus/grpo/paired/compare.py",
        }:
            # Only these reviewed pure prompt factories. Never import a driver or run a benchmark.
            factory, digest = (
                ("panel", "ed5466763a31c0b9febc560cba000b673987224a637f6ffe2a71d657ff415086")
                if name == "retention.py"
                else ("controls", "df38b47ca167e7a51cf79597eacf934ecde6ca051bee51673302186a1c46aba2")
            )
            source = read(p)
            node = next(
                n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == factory
            )
            code = ast.get_source_segment(source, node)
            if sha(code) != digest:
                raise ValueError("review changed prompt factory before rebuilding")
            scope = {
                "random": random,
                "__builtins__": {f.__name__: f for f in (range, sum, str, dict, enumerate, map, sorted)},
            }
            exec(code, scope)
            for i, row in enumerate(scope[factory]()):
                if factory == "panel":
                    add(row["id"], row["prompt"])
                else:
                    add(f"grpo-{row[0]}-{i}", row[1])
        elif rel.endswith("first-run/collect_reads.py"):
            code = ast.parse(read(p))
            factory = next(n for n in code.body if isinstance(n, ast.FunctionDef) and n.name == "fixture")
            for branch in factory.body:
                if isinstance(branch, ast.If):
                    key = branch.test.comparators[0].value + "-8"
                    files, fields, question = branch.body[-1].value.elts
                    add(
                        key,
                        question.value
                        + " Respond with only a JSON object with these keys: "
                        + ", ".join(k.value for k in fields.keys)
                        + ".",
                        paths=[k.value for k in files.keys],
                    )
        elif rel in {
            "operator/lab/history.py",
            "operator/lab/restraint.py",
            "operator/lab/read_control.py",
            "operator/experiment.py",
            "operator/lab/format_probe.py",
            "operator/lab/dev/desktop.py",
            "operator/lab/dev/applications.py",
            "inkling-corpus/direct/probes.py",
            "inkling-corpus/direct03/panel.py",
            "inkling-corpus/direct04/panel.py",
        }:
            for node in ast.walk(ast.parse(read(p))):
                if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "add":
                    family, prompt = map(ast.literal_eval, node.args[:2])
                    for state in ("correct", "broken", "conflict"):
                        add(f"{family}-{state}", prompt + " If it is already correct, make no changes.")
                if not isinstance(node, ast.Assign):
                    continue
                target = getattr(node.targets[0], "id", "")
                if target == "PROMPT":
                    add("clock-v1", ast.literal_eval(node.value))
                elif target in {"PROMPTS", "requests"}:
                    for i, prompt in enumerate(ast.literal_eval(node.value)):
                        add(f"{p.stem}-{i}", prompt)
                elif target == "SCENARIOS":
                    for i, (_, question) in enumerate(ast.literal_eval(node.value)):
                        add(
                            f"restraint-{i}",
                            "Cancel that plan. Use no tools. Just answer in chat. " + question,
                        )
                elif target == "names" and name == "read_control.py":
                    for word in node.value.func.value.value.split():
                        stem = f"What is the first word of {word}.txt? "
                        add(
                            f"read-{word}",
                            stem
                            + f'The complete text is "{word.title()} in the morning." Reply directly without tools.',
                        )
                        add(
                            f"read-{word}",
                            stem
                            + f"The text is unavailable here. Call the read tool once with path {word}.txt to find out.",
                        )
                elif target == "cases" and name == "probes.py":
                    for key, prompt, old, *_ in ast.literal_eval(node.value):
                        add(key, prompt)
                        add(
                            key,
                            prompt
                            + "\nKeep the render(value) export. Only edit widget.mjs.\n\n--- widget.mjs (100644) ---\nexport function render(value) {\n  "
                            + old
                            + "\n}\n",
                        )
                elif target == "groups" and name == "panel.py":
                    for group, pairs in ast.literal_eval(node.value).items():
                        for i, (q, _) in enumerate(pairs):
                            add(f"panel-{group}-{i}", q)
                            add(
                                f"panel-{group}-{i}",
                                q + " Give only the answer without explanation or extra punctuation.",
                            )

    if len(tasks) < 500 or len(prompts) < 500 or "None" in tasks:
        raise ValueError("incomplete workspace or missing task IDs")
    return dict(
        schema=1,
        sources=sources,
        tasks=tasks,
        prompts=prompts,
        gram_format="base64 of sorted first 8 bytes of SHA-256 per unique normalized character and word 8-gram",
        aliases=aliases | reserved,
        repositories=urls,
        commits=commits,
        extra_prompt_hashes=hashes,
        forbidden=[
            "omarchy46-harbor-bench",
            "omarchy-github-eval",
            "sybil_benchmark_audit_data",
            "inkling-corpus",
            "benchmark.jsonl",
            "omarchy80",
            "omarchy-repair-80",
            "builder-pair",
            "inkling-night",
            "eval_exclusion_manifest",
        ],
    )


def self_check_families(seed=100_000):
    """Self-enforce the firewall across every discovered environment family."""
    from .firewall import ContaminationFirewall, SEED_NAMESPACES
    from .registry import discover_envs

    envs = discover_envs()
    if len(envs) < 50:
        raise ValueError(f"expected all 50 families, discovered {len(envs)}")
    split = "train" if SEED_NAMESPACES["train"][0] <= seed < SEED_NAMESPACES["train"][1] else "val"
    gate = ContaminationFirewall(split)
    checked = 0
    failures = []
    for name, gen in envs.items():
        for tier in gen.supported_tiers:
            task = gen.generate(seed, tier)
            report = gate.check_instance(task)
            checked += 1
            if not report.passed:
                failures.append((task.task_id, report.reasons))
    if failures:
        raise ValueError(f"firewall self-check failed: {failures[:5]}")
    return {"families": len(envs), "tiers_checked": checked, "failed": 0}


self_check = self_check_families


if __name__ == "__main__":
    check = self_check_families()
    data = build()
    raw = json.dumps(data, sort_keys=True, default=sorted, indent=1) + "\n"
    MANIFEST.write_text(raw)
    print({k: len(v) for k, v in data.items() if isinstance(v, (dict, set))}, sha(raw), check)
