"""Export contamination-audited local HF/OpenEnv staging datasets.

CPU-only and never uploads anywhere. Every exported row is regenerated from
its family generator where applicable and rechecked against
ContaminationFirewall before any staging file is committed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from core.firewall import PIN, ContaminationFirewall, infer_split
from core.registry import discover_envs
from core.types import TaskInstance
from trainer.curriculum import Task

from . import DATA
from .build_general_anchors import check_anchor

SCHEMA = "omarchy.hf_export.audit.v1"

SOURCES = {
    "train_prompts.jsonl": ("rl_prompts_train.jsonl", "train"),
    "val_prompts.jsonl": ("rl_prompts_val.jsonl", "val"),
    "anchors_text.jsonl": ("general_anchors_text.jsonl", "anchor"),
}
OPTIONAL_SFT = ("sft_clean.jsonl", "sft_teacher_clean.jsonl")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read_jsonl(path):
    paths = Path(path)
    require(paths.is_file(), f"missing source dataset: {paths}")
    rows = []
    with paths.open() as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{paths}: invalid JSON at line {number}: {exc}") from exc
            require(isinstance(row, dict), f"{paths}: line {number} is not an object")
            rows.append(row)
    require(rows, f"empty source dataset: {paths}")
    return rows


def dump_jsonl(path, rows):
    with Path(path).open("w") as stream:
        for row in rows:
            stream.write(
                json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
            )


def firewall_prompt(task, gate, labels):
    report = gate.check_instance(task)
    require(report.passed, f"{labels}: firewall rejected row: {report.reasons}")
    return report


def audit_prompt_row(kind, index, row, registry):
    require(
        set(row) == {"label", "prompt", "metadata", "expect_no_mutation"} and row["label"] == "",
        f"{kind} row {index}: unexpected RL manifest schema",
    )
    meta = row["metadata"]
    require(isinstance(meta, dict), f"{kind} row {index}: metadata is not an object")
    require(
        set(meta) == {"env_family", "tier", "seed", "split"},
        f"{kind} row {index}: unexpected metadata fields",
    )
    identity = Task(**meta)
    expected_split = "dev" if kind == "val" else "train"
    require(
        identity.split == expected_split and meta == vars(identity),
        f"{kind} row {index}: trainer split mismatch",
    )
    require(identity.env_family in registry, f"{kind} row {index}: unknown family {identity.env_family}")
    task = registry[identity.env_family].generate(identity.seed, identity.tier)
    require(
        (task.env_family, task.seed, task.tier) == (
            identity.env_family,
            identity.seed,
            identity.tier,
        ),
        f"{kind} row {index}: generator identity mismatch",
    )
    require(task.prompt == row["prompt"], f"{kind} row {index}: regeneration prompt mismatch")
    require(
        task.expect_no_mutation is row["expect_no_mutation"],
        f"{kind} row {index}: restraint flag mismatch",
    )
    gate = ContaminationFirewall("val" if kind == "val" else "train")
    firewall_prompt(task, gate, f"{kind} row {index}")
    return task


def audit_anchor_row(index, row):
    require(
        set(row) == {"split", "seed", "category", "prompt", "completion"} and row["split"] == "train",
        f"anchor row {index}: unexpected schema",
    )
    check_anchor(row)
    task = TaskInstance("general", row["seed"], 1, f"general:s{row['seed']}", row["prompt"])
    firewall_prompt(task, ContaminationFirewall(infer_split(row["seed"])), f"anchor row {index}")
    return task


def scan_text(row, key):
    if isinstance(row, str):
        yield key, row
    elif isinstance(row, dict):
        for name, value in row.items():
            yield from scan_text(value, f"{key}.{name}")
    elif isinstance(row, list):
        for number, value in enumerate(row):
            yield from scan_text(value, f"{key}[{number}]")


def audit_sft_row(index, row, registry):
    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else row
    env_family = meta.get("env_family")
    require(isinstance(env_family, str) and env_family in registry, f"sft row {index}: unknown family")
    seed, tier = meta.get("seed"), meta.get("tier")
    require(type(seed) is int and type(tier) is int, f"sft row {index}: invalid seed/tier")
    require(
        row.get("split", meta.get("split")) == "train",
        f"sft row {index}: split must be train",
    )
    task = registry[env_family].generate(seed, tier)
    if isinstance(row.get("prompt"), str):
        require(
            row["prompt"] == task.prompt or task.prompt in row["prompt"],
            f"sft row {index}: prompt does not match generated task",
        )
    require(
        row.get("reward", 1.0) == 1.0,
        f"sft row {index}: only reward-1 trajectories may be exported",
    )
    gate = ContaminationFirewall("train")
    firewall_prompt(task, gate, f"sft row {index}")
    for label, text in scan_text({k: v for k, v in row.items() if k not in {"sha256", "task_sha256"}}, "row"):
        if not text.strip() or text == task.prompt:
            continue
        probe = TaskInstance(task.env_family, task.seed, task.tier, task.task_id, text)
        report = gate.check_instance(probe)
        require(report.passed, f"sft row {index}: {label}: firewall rejected text: {report.reasons}")
    return task



def _audit_job(job):
    kind, index, row = job
    registry = discover_envs()
    if kind == "anchor":
        audit_anchor_row(index, row)
    elif kind == "sft":
        audit_sft_row(index, row, registry)
    else:
        audit_prompt_row(kind, index, row, registry)


def audit_rows(kind, rows, registry=None):
    if registry is not None or len(rows) < 32:
        registry = registry if registry is not None else discover_envs()
        for index, row in enumerate(rows):
            if kind == "anchor":
                audit_anchor_row(index, row)
            elif kind == "sft":
                audit_sft_row(index, row, registry)
            else:
                audit_prompt_row(kind, index, row, registry)
        return
    workers = min(8, os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(_audit_job, ((kind, index, row) for index, row in enumerate(rows)), chunksize=16))


def origin_label(generator):
    origin = getattr(generator, "origin", None)
    if not isinstance(origin, tuple) or len(origin) != 2:
        return "procedural"
    repo, pr = origin
    sha = None
    if hasattr(generator, "pinned_source"):
        sha = generator.pinned_source(repo, pr)
    else:
        try:
            from envs.github_prs.pr_miner import source as catalog_source

            sha = catalog_source(repo, pr)
        except Exception:
            sha = None
    if sha:
        return f"{repo}#{pr} @ `{sha}`"
    return f"{repo}#{pr}"


def family_table(registry):
    lines = [
        "| Family | Tiers | Origin | Description |",
        "|---|---|---|---|",
    ]
    for name in sorted(registry):
        generator = registry[name]
        description = str(getattr(generator, "description", "")).replace("|", "/").replace("\n", " ")
        lines.append(
            f"| `{name}` | {', '.join(map(str, generator.supported_tiers))} | "
            f"{origin_label(generator)} | {description} |"
        )
    return "\n".join(lines)


def dataset_card(report, registry):
    rows_table = [
        "| File | Rows | SHA-256 |",
        "|---|---|---|",
    ]
    for name, info in sorted(report["files"].items()):
        rows_table.append(f"| `{name}` | {info['rows'] if info['rows'] is not None else '-'} | `{info['sha256']}` |")
    skipped = "\n".join(f"- `{item['name']}`: {item['reason']}" for item in report["skipped"]) or "- none"
    return f"""---
pretty_name: Omarchy RL Gym Local Export
tags:
  - reinforcement-learning
  - agent-environments
  - openenv
---

# Omarchy RL Gym local Hugging Face export

This directory is a contamination-audited local staging snapshot generated by
`python3 -B -m data_factory.export_hf`. **It is never uploaded or published by this tool.**

## Contamination firewall

- Exclusion manifest SHA-256: `{PIN}`
- Audited rows: {report['firewall']['checked_rows']}
- Rejected rows: {report['firewall']['rejected_rows']}
- All exported rows pass `ContaminationFirewall`: `{report['firewall']['all_passed']}`
- Seed partitions remain disjoint (`train >= 100000`, `val` 10000..99999, anchors >= 600000).

## Files

{chr(10).join(rows_table)}

`sft_clean.jsonl` is optional and present only when `datasets/sft_teacher_clean.jsonl` exists.

Skipped optional sources:
{skipped}

### Schemas

- `train_prompts.jsonl`, `val_prompts.jsonl`: `{{prompt, label, metadata, expect_no_mutation}}`
  where metadata is `{{env_family, tier, seed, split}}`.
- `anchors_text.jsonl`: `{{seed, split, category, prompt, completion}}`.
- `sft_clean.jsonl` (when present): verified teacher/SFT trajectory JSON objects with no private oracle fields.

## OpenEnv / gym usage

```python
from core.protocol import OmarchyRLEnv
from core.sandbox_pool import ContainerSandbox

with ContainerSandbox() as box:
    env = OmarchyRLEnv(box)
    prompt, info = env.reset("locale_availability_guard", seed=100000, tier=1)
    result = env.step({{"name": "bash", "arguments": {{"command": "ls -la"}}}})
    env.close()
```

HTTP server mode exposes `POST /episodes/reset` and `POST /episodes/{{id}}/step`;
`python3 -m uvicorn core.server:app --host 127.0.0.1 --port 8088` starts it.
Rewards stay binary and all sandbox work is CPU-only (`omarchy-sandbox:4.6`, no GPUs).

## Discovered families ({report['discovered_families']})

{family_table(registry)}

## Checksums

Verify with `python3 -B -c "from data_factory.export_hf import verify_checksums; verify_checksums('datasets/hf_export')"`
(`checksums.sha256` uses standard `<sha256>  <filename>` lines).
"""


def export(out_dir=None, data_dir=None, registry=None, dry_run=False):
    out_dir = Path(out_dir) if out_dir is not None else DATA / "hf_export"
    data_dir = Path(data_dir) if data_dir is not None else DATA
    custom_registry = registry is not None
    registry = registry if registry is not None else discover_envs()
    exported = {}
    audited_rows = 0
    summary_datasets = {}
    skipped = []

    for output_name, (source_name, kind) in SOURCES.items():
        source_path = data_dir / source_name
        rows = read_jsonl(source_path)
        families = {}
        healthy = {}
        explicit_registry = registry if custom_registry else None
        audit_rows(kind, rows, explicit_registry)
        for row in rows:
            if kind != "anchor":
                family = row["metadata"]["env_family"]
                families[family] = families.get(family, 0) + 1
                healthy[family] = healthy.get(family, 0) + int(bool(row["expect_no_mutation"]))
        exported[output_name] = rows
        audited_rows += len(rows)
        rates = {
            family: round(healthy[family] / families[family], 6)
            for family in sorted(families)
        }
        summary_datasets[output_name] = dict(
            source=str(source_name),
            rows=len(rows),
            families=families,
            healthy_rate=rates,
        )

    optional_name, optional_source = OPTIONAL_SFT
    optional_path = data_dir / optional_source
    if optional_path.is_file():
        rows = read_jsonl(optional_path)
        audit_rows("sft", rows, registry if custom_registry else None)
        exported[optional_name] = rows
        audited_rows += len(rows)
        summary_datasets[optional_name] = dict(
            source=str(optional_source),
            rows=len(rows),
            families={},
            healthy_rate={},
        )
    else:
        skipped.append(dict(name=optional_name, reason=f"source {optional_source} not present"))

    if dry_run:
        return dict(
            schema=SCHEMA,
            dry_run=True,
            out=str(out_dir),
            row_counts={name: len(rows) for name, rows in exported.items()},
            datasets=summary_datasets,
            skipped=skipped,
            discovered_families=len(registry),
            firewall=dict(
                manifest_sha256=PIN,
                checked_rows=audited_rows,
                rejected_rows=0,
                all_passed=True,
            ),
        )

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=out_dir.parent, prefix=".hf_export."))
    try:
        for name, rows in exported.items():
            dump_jsonl(staging / name, rows)
        files_report = {}
        for name in sorted(exported):
            files_report[name] = dict(
                rows=len(exported[name]),
                sha256=sha256_file(staging / name),
            )
        report = dict(
            schema=SCHEMA,
            out_dir=str(out_dir),
            firewall=dict(
                manifest_sha256=PIN,
                checked_rows=audited_rows,
                rejected_rows=0,
                all_passed=True,
            ),
            row_counts={name: len(rows) for name, rows in exported.items()},
            datasets=summary_datasets,
            files=files_report,
            skipped=skipped,
            discovered_families=len(registry),
            family_names=sorted(registry),
            pyarrow_available=_pyarrow_available(),
            format="jsonl",
        )
        card = dataset_card(report, registry)
        (staging / "README.md").write_text(card, encoding="utf-8")
        report["files"]["README.md"] = dict(rows=None, sha256=sha256_file(staging / "README.md"))
        audit_proof_path = staging / "audit_proof.json"
        audit_proof_path.write_text(
            json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        checksum_names = sorted([*report["files"].keys(), "audit_proof.json"])
        lines = [
            f"{sha256_file(staging / name)}  {name}\n"
            for name in checksum_names
        ]
        (staging / "checksums.sha256").write_text("".join(lines), encoding="utf-8")
        if out_dir.exists():
            shutil.rmtree(out_dir)
        staging.rename(out_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return report


def _pyarrow_available():
    try:
        import pyarrow  # noqa: F401
    except Exception:
        return False
    return True


def verify_checksums(out_dir=None):
    out_dir = Path(out_dir) if out_dir is not None else DATA / "hf_export"
    checksum_path = out_dir / "checksums.sha256"
    require(checksum_path.is_file(), f"missing checksums file: {checksum_path}")
    checked = {}
    for number, line in enumerate(checksum_path.read_text().splitlines(), 1):
        require("  " in line, f"malformed checksum line {number}")
        expected, name = line.split("  ", 1)
        target = out_dir / name
        require(target.is_file(), f"missing exported file: {name}")
        actual = sha256_file(target)
        require(expected == actual, f"checksum mismatch for {name}")
        checked[name] = actual
    require("audit_proof.json" in checked, "audit_proof.json missing from checksums")
    proof = json.loads((out_dir / "audit_proof.json").read_text())
    require(proof["firewall"]["all_passed"], "audit proof does not record passing firewall")
    for name, info in proof["files"].items():
        require(name in checked and checked[name] == info["sha256"], f"audit proof mismatch for {name}")
    return checked


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DATA / "hf_export")
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    report = export(args.out, args.data_dir, dry_run=args.dry_run)
    summary = {
        key: report[key]
        for key in ("schema", "dry_run", "out", "row_counts", "skipped", "discovered_families", "firewall")
        if key in report
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
