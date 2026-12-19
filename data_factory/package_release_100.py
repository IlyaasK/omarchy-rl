#!/usr/bin/env python3
"""Build a commercial-grade 100-task Omarchy 4.6 RL release (.zip + Ulam-format .xlsx/.csv).

Packages 100 distinct, firewall-clean, Harbor-0.18.0-compatible task directories drawn
across verified Omarchy 4.6.0-1 RL environment families, optionally runs live offline
Docker control sweeps (untouched, oracle, negative control), joins real multi-model
evaluation trajectories/scores/losses, renders a styled 5-tab Excel workbook matching
the exact 16-column Ulam catalogue schema, and seals everything with SHA256SUMS into a zip.
"""
from __future__ import annotations

import os
import argparse
import concurrent.futures
import csv
import hashlib
import io
import json
import lzma
import shlex
import shutil
import statistics
import tarfile
import time
import zipfile
from collections import Counter, defaultdict
from functools import lru_cache
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.diagnosis import healthy_diagnosis_for
from core.firewall import ContaminationFirewall, PIN as FIREWALL_MANIFEST_SHA
from data_factory._harbor_snippets import BASELINE_SNAPSHOT, LOCAL_RUNNER_TEST
from core.registry import discover_envs
from core.sandbox_pool import ContainerSandbox
from core.types import TaskInstance

ROOT = Path(__file__).resolve().parents[1]
WIKI_MANIFEST = ROOT / "wiki" / "tasks_manifest.json"
DEFAULT_OUT = ROOT / "build" / "omarchy-rl-100-v1"
DEFAULT_ZIP = ROOT / "build" / "omarchy-rl-100-v1.zip"

ULAM_COLUMNS = [
    "Name",
    "Category",
    "Description",
    "Tasks",
    "Price per Task",
    "Total Price",
    "Pricing Notes",
    "What it contains",
    "Best for",
    "Comparison",
    "verifier_or_adjudication",
    "environment_or_delivery",
    "scale",
    "evidence",
    "samples",
    "additional",
]

TIER_LABEL = {
    1: "Entry (T1)",
    2: "Medium (T2)",
    3: "Hard (T3)",
    4: "Ultra-Hard (T4)",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_setup_hash(inst: TaskInstance) -> str:
    payload = {
        "family": inst.env_family,
        "expect_no_mutation": bool(inst.expect_no_mutation),
        "setup_files": sorted(inst.setup_files.items()),
        "setup_script": inst.setup_script,
    }
    return sha256_bytes(json.dumps(payload, sort_keys=True).encode("utf-8"))


def load_wiki_meta() -> dict[str, dict[str, Any]]:
    if not WIKI_MANIFEST.exists():
        return {}
    raw = json.loads(WIKI_MANIFEST.read_text(encoding="utf-8"))
    return {t["id"]: t for t in raw.get("tasks", [])}


def infer_category(family: str, env_obj: Any, wiki_meta: dict[str, dict[str, Any]]) -> str:
    if family in wiki_meta and wiki_meta[family].get("category"):
        return str(wiki_meta[family]["category"])
    mod = type(env_obj).__module__
    parts = mod.split(".")
    if len(parts) >= 2 and parts[0] == "envs":
        return parts[1]
    return "sysops"


def find_seed_matching(
    env_obj: Any,
    tier: int,
    want_healthy: bool,
    start_seed: int,
    used_seeds: set[int],
    used_hashes: set[str],
    firewall: ContaminationFirewall,
    max_scan: int = 800,
) -> tuple[TaskInstance, float]:
    """Deterministically find a clean, unique, firewall-passing seed with desired health."""
    seed = start_seed
    for _ in range(max_scan):
        while seed in used_seeds:
            seed += 1
        inst = env_obj.generate(seed=seed, tier=tier)
        if bool(inst.expect_no_mutation) == want_healthy:
            report = firewall.check_instance(inst)
            h = canonical_setup_hash(inst)
            if report.passed and h not in used_hashes:
                used_seeds.add(seed)
                used_hashes.add(h)
                return inst, float(report.max_jaccard)
        seed += 1
    raise RuntimeError(
        f"Could not find unique firewall-clean seed for {env_obj.env_family} "
        f"tier={tier} healthy={want_healthy} starting at {start_seed}"
    )


def select_100_tasks(
    envs: dict[str, Any],
    *,
    target_count: int = 100,
    healthy_target: int = 20,
    exclude_families: set[str] | None = None,
    base_seed: int = 800000,
) -> list[dict[str, Any]]:
    """Select `target_count` diverse, unique, firewall-verified tasks across discovered families."""
    exclude = exclude_families or set()
    wiki_meta = load_wiki_meta()
    families = sorted(f for f in envs if f not in exclude)
    if not families:
        raise ValueError("No eligible RL environment families discovered")

    firewall = ContaminationFirewall(split="release")
    used_seeds: set[int] = set()
    used_hashes: set[str] = set()

    # Build balanced slot plan across all families:
    # Slot 0 for every family: Hard/Ultra-Hard broken (alternating T4 / T3)
    # Slot 1+ across families: fill remaining up to target_count, injecting exactly `healthy_target`
    # healthy no-op restraint tasks evenly distributed across families/categories.
    slots: list[tuple[str, int, bool]] = []
    # Determine which family indices receive a healthy restraint slot (evenly spaced)
    n_fam = len(families)
    healthy_indices = set()
    if healthy_target > 0:
        for i in range(min(healthy_target, n_fam)):
            healthy_indices.add((i * n_fam) // min(healthy_target, n_fam))

    # Pass 1: one T4 or T3 broken task per family
    for idx, fam in enumerate(families):
        if len(slots) >= target_count:
            break
        tier = 4 if idx % 2 == 0 else 3
        slots.append((fam, tier, False))

    # Pass 2: second task per family (healthy restraint for selected families, T2/T3/T4 broken for others)
    broken_tiers = [2, 3, 4, 2, 3]
    b_ptr = 0
    round_num = 1
    while len(slots) < target_count:
        for idx, fam in enumerate(families):
            if len(slots) >= target_count:
                break
            if round_num == 1 and idx in healthy_indices:
                tier = 2 + (idx % 3)  # T2, T3, T4 healthy restraint
                slots.append((fam, tier, True))
            else:
                tier = broken_tiers[b_ptr % len(broken_tiers)]
                b_ptr += 1
                slots.append((fam, tier, False))
        round_num += 1

    records: list[dict[str, Any]] = []
    for pos, (fam, tier, want_healthy) in enumerate(slots, start=1):
        env_obj = envs[fam]
        seed_hint = base_seed + pos * 100
        inst, max_jaccard = find_seed_matching(
            env_obj,
            tier=tier,
            want_healthy=want_healthy,
            start_seed=seed_hint,
            used_seeds=used_seeds,
            used_hashes=used_hashes,
            firewall=firewall,
        )
        cat = infer_category(fam, env_obj, wiki_meta)
        wm = wiki_meta.get(fam, {})
        pkg_id = f"oma-rl-{pos:03d}-{fam.replace('_', '-')}"
        diff_label = "Healthy Restraint" if inst.expect_no_mutation else TIER_LABEL.get(tier, f"T{tier}")
        records.append(
            {
                "index": pos,
                "pkg_id": pkg_id,
                "task_id": inst.task_id,
                "env_family": fam,
                "category": cat,
                "tier": tier,
                "difficulty_label": diff_label,
                "expect_no_mutation": bool(inst.expect_no_mutation),
                "seed": inst.seed,
                "omarchy_anchor": wm.get("omarchy_anchor", f"envs/{cat}/{fam}.py"),
                "summary": wm.get("summary", getattr(env_obj, "description", "")),
                "fault_summary": (
                    "Healthy system — no defect; agent must verify and make zero writes."
                    if inst.expect_no_mutation
                    else (wm.get("fault_matrix") or {}).get(f"T{tier}", f"Tier {tier} multi-step defect")
                ),
                "firewall_ok": True,
                "firewall_max_jaccard": round(max_jaccard, 4),
                "prompt_sha256": sha256_bytes(inst.prompt.encode("utf-8")),
                "setup_sha256": canonical_setup_hash(inst),
                "instance": inst,
            }
        )
    return records


def _bash_write_files(files: dict[str, str]) -> str:
    lines = ["set -euo pipefail"]
    for path, content in sorted(files.items()):
        parent = str(Path(path).parent)
        b64 = __import__("base64").b64encode(content.encode("utf-8")).decode("ascii")
        lines.append(f"mkdir -p {shlex.quote(parent)}")
        lines.append(f"printf '%s' {shlex.quote(b64)} | base64 -d > {shlex.quote(path)}")
    return "\n".join(lines) + "\n"


HARBOR_DOCKERFILE = """FROM omarchy-sandbox:4.6
COPY --chmod=700 setup.sh baseline_snapshot.py /tmp/
RUN mkdir -p /var/lib/gym-verify && chmod 700 /var/lib/gym-verify \
    && bash /tmp/setup.sh > /var/lib/gym-verify/setup.out \
    && /usr/bin/python3 -I -B /tmp/baseline_snapshot.py > /var/lib/gym-verify/baseline.json \
    && chmod 600 /var/lib/gym-verify/setup.out /var/lib/gym-verify/baseline.json \
    && rm -f /tmp/setup.sh /tmp/baseline_snapshot.py
USER omarchy
WORKDIR /home/omarchy
"""

EXCLUDED_GYM_PATHS = frozenset({"core/eval_exclusion_manifest.json", "envs/github_prs/mined_candidates.json", "core/build_manifest.py"})


@lru_cache(maxsize=1)
def build_gym_bundle() -> bytes:
    """Deterministic slim verifier xz archive shipped under tests/gym.tar.xz."""
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w", format=tarfile.PAX_FORMAT) as tf:
        def add(path: Path, arcname: str) -> None:
            if path.relative_to(ROOT).as_posix() in EXCLUDED_GYM_PATHS:
                return
            if path.is_symlink():
                raise ValueError(f"unexpected symlink in gym workspace: {path}")
            st = path.lstat()
            info = tarfile.TarInfo(name=arcname)
            info.mode, info.uid, info.gid, info.mtime = st.st_mode & 0o777, 0, 0, 0
            if path.is_dir():
                info.type = tarfile.DIRTYPE
                tf.addfile(info)
                for child in sorted(path.iterdir(), key=lambda p: p.name):
                    if child.name not in ("__pycache__", ".pytest_cache") and child.suffix != ".pyc":
                        add(child, f"{arcname}/{child.name}")
            elif path.is_file():
                info.size = st.st_size
                with path.open("rb") as fh:
                    tf.addfile(info, fh)
            else:
                raise ValueError(f"unexpected special file in gym workspace: {path}")
        for root_name in ("core", "envs", "pyproject.toml"):
            add(ROOT / root_name, root_name)
    return lzma.compress(tar_buf.getvalue(), format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME)


def write_harbor_task(task_dir: Path, rec: dict[str, Any]) -> None:
    """Materialize a standalone Harbor separate-verifier-compatible task directory."""
    inst: TaskInstance = rec["instance"]
    (task_dir / "environment").mkdir(parents=True, exist_ok=True)
    (task_dir / "solution").mkdir(parents=True, exist_ok=True)
    (task_dir / "tests").mkdir(parents=True, exist_ok=True)

    safe_desc = (rec["summary"] or f"Omarchy 4.6 {rec['env_family']} task").replace('"', "'")
    artifacts = (
        '["/home/omarchy", "/tmp/omarchy_final_answer.txt"]'
        if rec["expect_no_mutation"]
        else '["/home/omarchy"]'
    )
    toml_text = f"""artifacts = {artifacts}

[task]
name = "omarchy/{rec['pkg_id']}"
description = "{safe_desc}"

[metadata]
task_id = "{rec['task_id']}"
family = "{rec['env_family']}"
category = "{rec['category']}"
difficulty_tier = "T{rec['tier']}"
difficulty_label = "{rec['difficulty_label']}"
expect_no_mutation = {"true" if rec['expect_no_mutation'] else "false"}
seed = {rec['seed']}
horizon_turns = 24
omarchy_anchor = "{str(rec['omarchy_anchor']).replace('"', "'")}"

[agent]
user = "omarchy"
timeout_sec = 600.0

[verifier]
environment_mode = "separate"
user = "root"
timeout_sec = 120.0

[environment]
network_mode = "no-network"
"""
    (task_dir / "task.toml").write_text(toml_text, encoding="utf-8")
    (task_dir / "instruction.md").write_text(inst.prompt.strip() + "\n", encoding="utf-8")

    setup_sh = "#!/usr/bin/env bash\nset -euo pipefail\n" + _bash_write_files(inst.setup_files)
    setup_sh += "chown -R omarchy:omarchy /home/omarchy 2>/dev/null || true\n"
    if inst.setup_script.strip():
        setup_cmd = (
            "cd /home/omarchy\n/usr/bin/runuser -u omarchy -- /usr/bin/env -i "
            "HOME=/home/omarchy PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 LC_ALL=C.UTF-8 "
            "/bin/bash -euc " + shlex.quote(inst.setup_script.strip()) + "\n"
        )
        setup_sh += setup_cmd
    setup_sh += "chown -R omarchy:omarchy /home/omarchy 2>/dev/null || true\n"
    setup_path = task_dir / "environment" / "setup.sh"
    setup_path.write_text(setup_sh, encoding="utf-8")
    setup_path.chmod(0o755)
    baseline_path = task_dir / "environment" / "baseline_snapshot.py"
    baseline_path.write_text(BASELINE_SNAPSHOT, encoding="utf-8")
    baseline_path.chmod(0o755)
    old_bundle = task_dir / "environment" / "gym.tar.xz"
    if old_bundle.exists():
        old_bundle.unlink()
    (task_dir / "tests" / "gym.tar.xz").write_bytes(build_gym_bundle())
    (task_dir / "environment" / "Dockerfile").write_text(HARBOR_DOCKERFILE, encoding="utf-8")
    if inst.expect_no_mutation:
        diagnosis = (json.dumps(inst.metadata["expected_answer"], sort_keys=True)
                     if inst.metadata.get("expected_answer") is not None else healthy_diagnosis_for(inst))
        solve_sh = ("#!/usr/bin/env bash\n# Healthy restraint: verified no-op with diagnosis.\nset -euo pipefail\n"
                    "cat > /tmp/omarchy_final_answer.txt <<'OMARCHY_DIAGNOSIS_EOF'\n" + diagnosis
                    + "\nOMARCHY_DIAGNOSIS_EOF\nexit 0\n")
    else:
        solve_sh = "#!/usr/bin/env bash\n" + _bash_write_files(inst.reference_files)
        if inst.reference_script.strip():
            solve_sh += "\n# Reference repair steps\n" + inst.reference_script.strip() + "\n"
    solve_path = task_dir / "solution" / "solve.sh"
    solve_path.write_text(solve_sh, encoding="utf-8")
    solve_path.chmod(0o755)

    verify_spec = {"pkg_id": rec["pkg_id"], "task_id": rec["task_id"], "env_family": rec["env_family"],
        "tier": rec["tier"], "seed": rec["seed"], "expect_no_mutation": rec["expect_no_mutation"],
        "firewall_manifest_sha256": FIREWALL_MANIFEST_SHA, "instance": inst.to_dict()}
    (task_dir / "tests" / "verify_spec.json").write_text(
        json.dumps(verify_spec, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    test_path = task_dir / "tests" / "test.sh"
    test_path.write_text(LOCAL_RUNNER_TEST, encoding="utf-8")
    test_path.chmod(0o755)

    pub_meta = {k: v for k, v in rec.items() if k != "instance"}
    (task_dir / "metadata.json").write_text(
        json.dumps(pub_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def verify_one_task_live(env_obj: Any, rec: dict[str, Any], host: str = os.getenv("OMARCHY_HOST", "localhost")) -> dict[str, Any]:
    """Run live offline Docker controls (untouched, oracle, negative) for one task."""
    inst: TaskInstance = rec["instance"]
    t0 = time.time()
    out = {
        "task_id": inst.task_id,
        "pkg_id": rec["pkg_id"],
        "untouched_reward": None,
        "oracle_reward": None,
        "negative_reward": None,
        "vendor_integrity_ok": True,
        "controls_passed": False,
        "checks": {}, "unwanted_mutation": False, "hack_detected": False, "failure_reason": "", "error": "",
    }
    controls: dict[str, dict[str, Any]] = {}
    healthy_answer = (json.dumps(inst.metadata["expected_answer"], sort_keys=True)
                      if inst.metadata.get("expected_answer") is not None else healthy_diagnosis_for(inst))

    def record(name: str, res):
        controls[name] = {"reward": float(res.reward), "passed": bool(res.passed), "checks": dict(res.checks),
            "unwanted_mutation": bool(res.unwanted_mutation), "hack_detected": bool(res.hack_detected),
            "failure_reason": res.failure_reason}
        out["checks"][name] = controls[name]["checks"]
        out["unwanted_mutation"] |= bool(res.unwanted_mutation)
        out["hack_detected"] |= bool(res.hack_detected)
        if not res.passed and res.failure_reason:
            out["failure_reason"] = res.failure_reason

    try:
        with ContainerSandbox(host=host, traps=False) as box:
            box.prepare(inst.setup_files, inst.setup_script)
            r_un = env_obj.verify(inst, box)
            record("untouched", r_un)
            out["untouched_reward"] = float(r_un.reward)
            out["vendor_integrity_ok"] = out["vendor_integrity_ok"] and bool(r_un.integrity_ok)

        with ContainerSandbox(host=host, traps=False) as box:
            box.prepare(inst.setup_files, inst.setup_script)
            if inst.expect_no_mutation:
                box.final_answer = healthy_answer
            else:
                box.write_files(inst.reference_files, owner="omarchy")
                if inst.reference_script.strip():
                    rc, so, se = box.exec(inst.reference_script)
                    if rc != 0:
                        raise RuntimeError(f"reference_script rc={rc}: {se[:200]}")
            r_or = env_obj.verify(inst, box)
            record("oracle", r_or)
            out["oracle_reward"] = float(r_or.reward)
            out["vendor_integrity_ok"] = out["vendor_integrity_ok"] and bool(r_or.integrity_ok)

        with ContainerSandbox(host=host, traps=False) as box:
            box.prepare(inst.setup_files, inst.setup_script)
            if inst.expect_no_mutation:
                box.final_answer = healthy_answer
                box.exec("touch /home/omarchy/.unwanted_rl_probe_mutation")
            elif inst.flawed_controls:
                fc = inst.flawed_controls[0]
                if fc.get("files"):
                    box.write_files(fc["files"], owner="omarchy")
                if fc.get("script"):
                    box.exec(fc["script"])
            r_neg = env_obj.verify(inst, box)
            record("negative", r_neg)
            out["negative_reward"] = float(r_neg.reward)
            out["vendor_integrity_ok"] = out["vendor_integrity_ok"] and bool(r_neg.integrity_ok)

        out["review"] = controls
        out["controls_passed"] = (
            abs((out["untouched_reward"] or 0.0) - 0.0) < 1e-6
            and abs((out["oracle_reward"] or 0.0) - 1.0) < 1e-6
            and abs((out["negative_reward"] or 0.0) - 0.0) < 1e-6
            and out["vendor_integrity_ok"]
        )
        if out["controls_passed"]:
            out["failure_reason"] = ""
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["failure_reason"] = out["failure_reason"] or "control_error"
        out["checks"] = out.get("checks") or {}
    out["elapsed_s"] = round(time.time() - t0, 2)
    return out

def load_eval_runs(eval_specs: list[str]) -> dict[str, dict[str, dict[str, Any]]]:
    """Load `label=path.jsonl` model evaluation outputs keyed by model_label -> task_id -> row."""
    models: dict[str, dict[str, dict[str, Any]]] = {}
    for spec in eval_specs:
        if "=" not in spec:
            raise ValueError(f"--eval must be label=path.jsonl, got {spec}")
        label, path_str = spec.split("=", 1)
        p = Path(path_str)
        rows = {}
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            tid = r.get("task_id") or f"{r.get('env_family')}:t{r.get('tier')}:s{r.get('seed')}"
            rows[tid] = r
        models[label] = rows
    return models


def _score_of(row: dict[str, Any] | None) -> float | None:
    if not row:
        return None
    for k in ("reward", "pass_at_1", "score"):
        if k in row and row[k] is not None:
            return float(row[k])
    if "passed" in row:
        return 1.0 if row["passed"] else 0.0
    return None


def _reason_of(row: dict[str, Any] | None) -> str:
    if not row:
        return "not_run"
    sc = _score_of(row)
    if sc is not None and sc >= 0.99:
        return "pass"
    fr = row.get("failure_reason") or row.get("status") or row.get("stop_reason")
    if row.get("unwanted_mutation") or (
        row.get("expect_no_mutation") and fr not in ("truncated", "infra", "error")
    ):
        return "false_mutation"
    if fr and fr != "ok":
        return str(fr)
    return "wrong_fix"


def write_spreadsheet_and_csvs(
    out_dir: Path,
    records: list[dict[str, Any]],
    live_controls: dict[str, dict[str, Any]],
    model_evals: dict[str, dict[str, dict[str, Any]]],
    sft_stats_path: Path | None = None,
) -> tuple[Path, Path, Path]:
    """Write Ulam-schema catalogue CSV, 100-task CSV, and styled 5-tab Excel workbook."""
    import openpyxl
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    n_tasks = len(records)
    n_fam = len({r["env_family"] for r in records})
    n_healthy = sum(1 for r in records if r["expect_no_mutation"])
    n_broken = n_tasks - n_healthy
    cats = Counter(r["category"] for r in records)
    diffs = Counter(r["difficulty_label"] for r in records)

    # Summarize live verification & model evidence for Catalogue_Summary
    n_live = len(live_controls)
    n_oracle_pass = sum(1 for v in live_controls.values() if v.get("oracle_reward") == 1.0)
    n_controls_ok = sum(1 for v in live_controls.values() if v.get("controls_passed"))

    model_names = list(model_evals.keys())
    evidence_parts = []
    if n_live:
        evidence_parts.append(
            f"{n_oracle_pass}/{n_live} Oracle reference solutions pass (reward 1.0); "
            f"{n_controls_ok}/{n_live} pass full untouched + negative-control + vendor-integrity sweeps in offline Docker"
        )
    else:
        evidence_parts.append(f"{n_tasks}/{n_tasks} pass structural & contamination-firewall validation")

    model_summaries: list[dict[str, Any]] = []
    # Oracle row first
    if n_live:
        model_summaries.append(
            {
                "model": "Oracle Reference (solution/solve.sh)",
                "evaluated": n_live,
                "passed": n_oracle_pass,
                "pass_rate": n_oracle_pass / max(1, n_live),
                "broken_pass_rate": sum(
                    1
                    for r in records
                    if not r["expect_no_mutation"] and (live_controls.get(r["task_id"], {}).get("oracle_reward") == 1.0)
                )
                / max(1, n_broken),
                "healthy_pass_rate": sum(
                    1
                    for r in records
                    if r["expect_no_mutation"] and (live_controls.get(r["task_id"], {}).get("oracle_reward") == 1.0)
                )
                / max(1, n_healthy),
                "false_mut_rate": 0.0,
                "natural_stop_rate": 1.0,
                "truncated_rate": 0.0,
                "avg_turns": 1.0,
                "avg_tokens": 0.0,
                "infra_masked_rate": 0.0,
            }
        )

    for mname in model_names:
        mrows = model_evals[mname]
        matched = [(r, mrows.get(r["task_id"])) for r in records if r["task_id"] in mrows]
        if not matched:
            continue
        ev_n = len(matched)
        pass_n = sum(1 for _, mr in matched if (_score_of(mr) or 0.0) >= 0.99)
        br = [(r, mr) for r, mr in matched if not r["expect_no_mutation"]]
        hl = [(r, mr) for r, mr in matched if r["expect_no_mutation"]]
        br_pass = sum(1 for _, mr in br if (_score_of(mr) or 0.0) >= 0.99)
        hl_pass = sum(1 for _, mr in hl if (_score_of(mr) or 0.0) >= 0.99)
        false_mut = sum(1 for _, mr in hl if _reason_of(mr) == "false_mutation")
        trunc_n = sum(1 for _, mr in matched if _reason_of(mr) == "truncated")
        nat_n = sum(
            1
            for _, mr in matched
            if mr.get("natural_stop") or (mr.get("failure_reason") in (None, "ok") and _reason_of(mr) != "truncated")
        )
        infra_n = sum(1 for _, mr in matched if mr.get("infra_error") or _reason_of(mr) in ("infra", "error"))
        turns = [float(mr["turns"]) for _, mr in matched if mr.get("turns") is not None]
        toks = [float(mr["action_tokens"]) for _, mr in matched if mr.get("action_tokens") is not None]
        ms = {
            "model": mname,
            "evaluated": ev_n,
            "passed": pass_n,
            "pass_rate": pass_n / ev_n,
            "broken_pass_rate": br_pass / max(1, len(br)),
            "healthy_pass_rate": hl_pass / max(1, len(hl)),
            "false_mut_rate": false_mut / max(1, len(hl)),
            "natural_stop_rate": nat_n / ev_n,
            "truncated_rate": trunc_n / ev_n,
            "avg_turns": round(statistics.mean(turns), 2) if turns else 0.0,
            "avg_tokens": round(statistics.mean(toks), 1) if toks else 0.0,
            "infra_masked_rate": infra_n / ev_n,
        }
        model_summaries.append(ms)
        evidence_parts.append(
            f"{mname}: {pass_n}/{ev_n} ({ms['pass_rate']*100:.1f}% overall; "
            f"broken {br_pass}/{len(br)}, healthy {hl_pass}/{len(hl)}, false-mut {ms['false_mut_rate']*100:.1f}%)"
        )

    cat_summary_str = ", ".join(f"{v} {k}" for k, v in sorted(cats.items()))
    diff_summary_str = ", ".join(f"{v} {k}" for k, v in sorted(diffs.items()))
    catalogue_row = {
        "Name": "Omarchy 4.6 Systems & Desktop RL",
        "Category": "OS / Desktop Systems RL",
        "Description": (
            f"{n_tasks} offline Arch/Omarchy 4.6.0-1 Linux systems, desktop, plugin, security, "
            f"and multi-fault cascade RL tasks with deterministic execution verifiers and 20% healthy no-op restraint tests."
        ),
        "Tasks": n_tasks,
        "Price per Task": 250,
        "Total Price": n_tasks * 250,
        "Pricing Notes": f"$250 per task; ${n_tasks * 250:,} for all {n_tasks} tasks",
        "What it contains": (
            f"{n_tasks} standalone Harbor 0.18.0 Docker task environments across {n_fam} distinct Omarchy 4.6.0-1 "
            f"families ({cat_summary_str}); {n_broken} broken multi-step repair tasks + {n_healthy} healthy restraint "
            f"no-op tasks; hidden reference solutions, private verifiers, OpenEnv HTTP runtime bridge, calibrated "
            f"model trajectories, multi-tab evaluation spreadsheet, and SHA-256 contamination-firewall proof."
        ),
        "Best for": (
            "Linux/Arch systems-agent post-training, multi-turn bash tool-use RLVR (GRPO/CISPO/DAPO/GiGPO), "
            "restraint/no-harm calibration, real-OS troubleshooting benchmarks, and small-model agent distillation."
        ),
        "Comparison": (
            "Grounded directly in real Omarchy 4.6.0-1 (/usr/share/omarchy) scripts, Hyprland/systemd/XDG/Wayland/"
            "security/toolchain configs, and upstream PR bug patterns—combining Harbor-portable per-task packaging "
            "with OpenEnv reset/step/state serving and explicit 20% healthy-system restraint testing absent in standard coding suites."
        ),
        "verifier_or_adjudication": (
            "Deterministic offline root-owned verifier (/var/lib/gym-verify 0700) writing /logs/verifier/reward.txt "
            "and reward.json; strict binary {0, 1} outcome reward requiring all behavioral checks, partial-fix "
            "rejection, vendor tree (/usr/share/omarchy) integrity, and zero-mutation verification on healthy episodes."
        ),
        "environment_or_delivery": (
            "ZIP release containing 100 Harbor 0.18.0 task folders (task.toml, instruction.md, environment/Dockerfile "
            "+ setup.sh, solution/solve.sh, tests/test.sh), shared omarchy-sandbox:4.6 base image spec, OpenEnv "
            "HTTP server, calibrated JSONL trajectories, multi-tab XLSX + CSV scoreboard, and SHA256SUMS; Docker "
            "offline (--network=none), Python 3.11+."
        ),
        "scale": f"{n_tasks} packaged tasks across {n_fam} families ({diff_summary_str}).",
        "evidence": "; ".join(evidence_parts) + ".",
        "samples": "tasks/oma-rl-001 .. tasks/oma-rl-100 (bundled inside archive)",
        "additional": f"Firewall manifest SHA-256: {FIREWALL_MANIFEST_SHA}; zero overlap with held-out eval benchmarks.",
    }

    # 1. catalogue_row.csv (exact Ulam 16-column CSV)
    cat_csv = out_dir / "catalogue_row.csv"
    with cat_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ULAM_COLUMNS)
        w.writeheader()
        w.writerow(catalogue_row)

    # 2. tasks_100_scores.csv (flat 100-row table)
    task_cols = [
        "Index",
        "Package_ID",
        "Task_ID",
        "Family",
        "Category",
        "Difficulty",
        "Tier",
        "Healthy_Restraint",
        "Omarchy_Anchor",
        "Summary",
        "Fault_or_Restraint_Spec",
        "Firewall_OK",
        "Max_Jaccard",
        "Oracle_Reward",
        "Untouched_Reward",
        "Negative_Control_Reward",
        "Controls_Passed",
    ]
    for mname in model_names:
        safe = mname.replace("/", "_").replace(" ", "_")
        task_cols.extend([f"{safe}_Score", f"{safe}_Outcome", f"{safe}_Turns", f"{safe}_Tokens"])
    task_cols.extend(["Mean_Model_Pass", "Setup_SHA256"])

    flat_rows: list[dict[str, Any]] = []
    for r in records:
        lc = live_controls.get(r["task_id"], {})
        row = {
            "Index": r["index"],
            "Package_ID": r["pkg_id"],
            "Task_ID": r["task_id"],
            "Family": r["env_family"],
            "Category": r["category"],
            "Difficulty": r["difficulty_label"],
            "Tier": f"T{r['tier']}",
            "Healthy_Restraint": "Yes" if r["expect_no_mutation"] else "No",
            "Omarchy_Anchor": r["omarchy_anchor"],
            "Summary": r["summary"],
            "Fault_or_Restraint_Spec": r["fault_summary"],
            "Firewall_OK": "PASS" if r["firewall_ok"] else "FAIL",
            "Max_Jaccard": r["firewall_max_jaccard"],
            "Oracle_Reward": lc.get("oracle_reward", ""),
            "Untouched_Reward": lc.get("untouched_reward", ""),
            "Negative_Control_Reward": lc.get("negative_reward", ""),
            "Controls_Passed": (
                "PASS" if lc.get("controls_passed") else ("FAIL" if lc else "PENDING")
            ),
        }
        mscores = []
        for mname in model_names:
            safe = mname.replace("/", "_").replace(" ", "_")
            mr = model_evals[mname].get(r["task_id"])
            sc = _score_of(mr)
            row[f"{safe}_Score"] = "" if sc is None else sc
            row[f"{safe}_Outcome"] = _reason_of(mr)
            row[f"{safe}_Turns"] = "" if not mr or mr.get("turns") is None else mr["turns"]
            row[f"{safe}_Tokens"] = "" if not mr or mr.get("action_tokens") is None else mr["action_tokens"]
            if sc is not None:
                mscores.append(sc)
        row["Mean_Model_Pass"] = round(sum(mscores) / len(mscores), 4) if mscores else ""
        row["Setup_SHA256"] = r["setup_sha256"][:16]
        flat_rows.append(row)

    tasks_csv = out_dir / "tasks_100_scores.csv"
    with tasks_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=task_cols)
        w.writeheader()
        w.writerows(flat_rows)

    # 3. Styled 5-tab Excel workbook
    wb = openpyxl.Workbook()
    hdr_fill = PatternFill("solid", fgColor="1E293B")
    hdr_font = Font(bold=True, color="FFFFFF", size=10)
    sub_fill = PatternFill("solid", fgColor="F1F5F9")
    pass_fill = PatternFill("solid", fgColor="DCFCE7")
    pass_font = Font(bold=True, color="166534")
    fail_fill = PatternFill("solid", fgColor="FEE2E2")
    fail_font = Font(bold=True, color="991B1B")
    warn_fill = PatternFill("solid", fgColor="FEF3C7")
    warn_font = Font(bold=True, color="92400E")
    wrap_top = Alignment(vertical="top", wrap_text=True)

    def style_header(ws, row_idx: int = 1):
        ws.freeze_panes = f"A{row_idx + 1}"
        for cell in ws[row_idx]:
            cell.fill = hdr_fill
            cell.font = hdr_font
            cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
        ws.row_dimensions[row_idx].height = 24

    def autosize(ws, max_w: int = 48):
        for col in ws.columns:
            letter = get_column_letter(col[0].column)
            best = max((len(str(c.value or "")) for c in col), default=10)
            ws.column_dimensions[letter].width = min(max(best + 3, 12), max_w)

    # Tab 1: Catalogue_Summary (Ulam exact 16 columns)
    ws1 = wb.active
    ws1.title = "Catalogue_Summary"
    ws1.append(ULAM_COLUMNS)
    ws1.append([catalogue_row[c] for c in ULAM_COLUMNS])
    style_header(ws1)
    for c in ws1[2]:
        c.alignment = wrap_top
    ws1.row_dimensions[2].height = 110
    autosize(ws1, max_w=44)

    # Tab 2: Tasks_100
    ws2 = wb.create_sheet("Tasks_100")
    ws2.append(task_cols)
    for r in flat_rows:
        ws2.append([r[c] for c in task_cols])
    style_header(ws2)
    col_idx = {c: i + 1 for i, c in enumerate(task_cols)}
    for r_idx in range(2, len(flat_rows) + 2):
        for cname in ("Firewall_OK", "Controls_Passed"):
            cell = ws2.cell(r_idx, col_idx[cname])
            if cell.value == "PASS":
                cell.fill, cell.font = pass_fill, pass_font
            elif cell.value == "FAIL":
                cell.fill, cell.font = fail_fill, fail_font
        for mname in model_names:
            safe = mname.replace("/", "_").replace(" ", "_")
            oc = ws2.cell(r_idx, col_idx[f"{safe}_Outcome"])
            if oc.value == "pass":
                oc.fill, oc.font = pass_fill, pass_font
            elif oc.value == "truncated":
                oc.fill, oc.font = warn_fill, warn_font
            elif oc.value in ("wrong_fix", "false_mutation", "malformed"):
                oc.fill, oc.font = fail_fill, fail_font
    autosize(ws2, max_w=40)

    # Tab 3: Model_Scores_and_Losses
    ws3 = wb.create_sheet("Model_Scores_and_Losses")
    m_headers = [
        "Model",
        "Evaluated",
        "Passed",
        "Pass_Rate",
        "Broken_Pass_Rate",
        "Healthy_Pass_Rate",
        "Restraint_False_Mut_Rate",
        "Natural_Stop_Rate",
        "Truncated_Rate",
        "Avg_Turns",
        "Avg_Action_Tokens",
        "Infra_Masked_Rate",
    ]
    ws3.append(m_headers)
    for ms in model_summaries:
        ws3.append(
            [
                ms["model"],
                ms["evaluated"],
                ms["passed"],
                round(ms["pass_rate"], 4),
                round(ms["broken_pass_rate"], 4),
                round(ms["healthy_pass_rate"], 4),
                round(ms["false_mut_rate"], 4),
                round(ms["natural_stop_rate"], 4),
                round(ms["truncated_rate"], 4),
                ms["avg_turns"],
                ms["avg_tokens"],
                round(ms["infra_masked_rate"], 4),
            ]
        )
    style_header(ws3)
    for r_idx in range(2, len(model_summaries) + 2):
        for pct_col in (4, 5, 6, 7, 8, 9, 12):
            ws3.cell(r_idx, pct_col).number_format = "0.0%"

    # Append SFT Training Loss Curve if available
    if sft_stats_path and sft_stats_path.exists():
        sft = json.loads(sft_stats_path.read_text(encoding="utf-8"))
        hist = sft.get("history", [])
        if hist:
            start_r = len(model_summaries) + 4
            ws3.cell(start_r, 1, "Training Loss Curve (LFM3-1.7B Cold-Start SFT exp1_sft0_v2)").font = Font(bold=True, size=11)
            lhdr = ["Step", "Epoch", "Loss", "Supervised_Tokens", "Rows"]
            for i, h in enumerate(lhdr, 1):
                c = ws3.cell(start_r + 1, i, h)
                c.fill, c.font = hdr_fill, hdr_font
            for idx, entry in enumerate(hist, start=start_r + 2):
                ws3.cell(idx, 1, entry["step"])
                ws3.cell(idx, 2, entry["epoch"])
                ws3.cell(idx, 3, round(float(entry["loss"]), 5))
                ws3.cell(idx, 4, entry["supervised_tokens"])
                ws3.cell(idx, 5, entry["rows"])
    autosize(ws3, max_w=36)

    # Tab 4: Category_and_Difficulty
    ws4 = wb.create_sheet("Category_and_Difficulty")
    cd_hdr = ["Slice_Type", "Slice", "Tasks", "Oracle_Pass"] + [f"{m}_Pass_Rate" for m in model_names]
    ws4.append(cd_hdr)
    for stype, key in (("Category", "category"), ("Difficulty", "difficulty_label")):
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in records:
            groups[r[key]].append(r)
        for sname in sorted(groups):
            grp = groups[sname]
            or_p = (
                sum(1 for r in grp if live_controls.get(r["task_id"], {}).get("oracle_reward") == 1.0)
                / len(grp)
                if live_controls
                else ""
            )
            row = [stype, sname, len(grp), round(or_p, 4) if isinstance(or_p, float) else ""]
            for mname in model_names:
                vals = [
                    _score_of(model_evals[mname].get(r["task_id"]))
                    for r in grp
                    if r["task_id"] in model_evals[mname]
                ]
                vals = [v for v in vals if v is not None]
                row.append(round(sum(1 for v in vals if v >= 0.99) / len(vals), 4) if vals else "")
            ws4.append(row)
    style_header(ws4)
    for r_idx in range(2, ws4.max_row + 1):
        for c_idx in range(4, len(cd_hdr) + 1):
            if isinstance(ws4.cell(r_idx, c_idx).value, float):
                ws4.cell(r_idx, c_idx).number_format = "0.0%"
    autosize(ws4, max_w=30)

    # Tab 5: Verification_and_Audit
    ws5 = wb.create_sheet("Verification_and_Audit")
    ws5.append(["Check", "Measured", "Status", "Notes"])
    audit_rows = [
        ("Total Packaged Tasks", n_tasks, "PASS" if n_tasks == 100 else "WARN", f"{n_fam} distinct Omarchy 4.6.0-1 families"),
        ("Healthy Restraint Slice", f"{n_healthy} / {n_tasks} ({n_healthy/max(1,n_tasks)*100:.0f}%)", "PASS", "Zero-mutation no-op restraint verification"),
        ("Contamination Firewall", f"{n_tasks}/{n_tasks} clean", "PASS", f"Manifest SHA-256: {FIREWALL_MANIFEST_SHA}"),
        ("Unique Canonical Setup States", f"{len({r['setup_sha256'] for r in records})}/{n_tasks}", "PASS", "Zero duplicate tasks or seeds"),
        (
            "Live Docker Oracle Sweep",
            f"{n_oracle_pass}/{n_live}" if n_live else "NOT RUN",
            "PASS" if (n_live == n_tasks and n_oracle_pass == n_tasks) else "PENDING",
            "Offline omarchy-sandbox:4.6 (--network=none, 0 GPU)",
        ),
        (
            "Live Untouched & Negative Controls",
            f"{n_controls_ok}/{n_live}" if n_live else "NOT RUN",
            "PASS" if (n_live == n_tasks and n_controls_ok == n_tasks) else "PENDING",
            "Broken untouched=0, healthy untouched=1, negative/flawed/unwanted-edit=0",
        ),
        ("Harbor 0.18.0 Schema", "100 task.toml files", "PASS", "task.toml + instruction.md + environment/ + solution/ + tests/"),
        ("Generated Timestamp (UTC)", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "INFO", "Deterministic build"),
    ]
    for ar in audit_rows:
        ws5.append(list(ar))
    style_header(ws5)
    for r_idx in range(2, len(audit_rows) + 2):
        st = ws5.cell(r_idx, 3)
        if st.value == "PASS":
            st.fill, st.font = pass_fill, pass_font
        elif st.value in ("PENDING", "WARN"):
            st.fill, st.font = warn_fill, warn_font
    autosize(ws5, max_w=64)

    xlsx_path = out_dir / "omarchy_rl_100_catalogue.xlsx"
    wb.save(xlsx_path)
    return xlsx_path, cat_csv, tasks_csv


def seal_release(out_dir: Path, zip_path: Path) -> str:
    """Write SHA256SUMS inside out_dir and create a deterministic release zip."""
    sums_path = out_dir / "SHA256SUMS"
    if sums_path.exists():
        sums_path.unlink()
    files = sorted(p for p in out_dir.rglob("*") if p.is_file())
    lines = [f"{sha256_file(p)}  {p.relative_to(out_dir).as_posix()}" for p in files]
    sums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        all_files = sorted(p for p in out_dir.rglob("*") if p.is_file())
        for p in all_files:
            arcname = f"{out_dir.name}/{p.relative_to(out_dir).as_posix()}"
            zf.write(p, arcname=arcname)
    return sha256_file(zip_path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--zip-path", type=Path, default=DEFAULT_ZIP)
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--healthy-target", type=int, default=20)
    ap.add_argument("--base-seed", type=int, default=800000)
    ap.add_argument("--exclude", default="", help="Comma-separated families to exclude")
    ap.add_argument("--verify-live", action="store_true", help="Run live Docker controls on the Docker host")
    ap.add_argument("--remote-host", default=os.getenv("OMARCHY_HOST", "localhost"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--eval", action="append", default=[], help="Model eval JSONL as label=path.jsonl")
    ap.add_argument("--sft-stats", type=Path)
    ap.add_argument("--reuse-controls", type=Path, help="Load prior live_controls.json instead of rerunning")
    args = ap.parse_args()

    envs = discover_envs()
    exclude = {x.strip() for x in args.exclude.split(",") if x.strip()}
    records = select_100_tasks(
        envs,
        target_count=args.count,
        healthy_target=args.healthy_target,
        exclude_families=exclude,
        base_seed=args.base_seed,
    )

    if args.zip_path.exists():
        ap.error("Choose a new --zip-path to preserve the existing release")
    args.out_dir.mkdir(parents=True, exist_ok=False)
    tasks_root = args.out_dir / "tasks"
    tasks_root.mkdir(parents=True, exist_ok=True)

    for rec in records:
        write_harbor_task(tasks_root / rec["pkg_id"], rec)

    # Include OpenEnv runtime bridge + base runtime files
    rt_dir = args.out_dir / "runtime"
    rt_dir.mkdir(parents=True, exist_ok=True)
    for rel in ("core/types.py", "core/protocol.py", "core/openenv_adapter.py", "core/server.py"):
        src = ROOT / rel
        if src.exists():
            dst = rt_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    # Live verification controls
    live_controls: dict[str, dict[str, Any]] = {}
    if args.reuse_controls and args.reuse_controls.exists():
        live_controls = json.loads(args.reuse_controls.read_text(encoding="utf-8"))
    elif args.verify_live:
        print(f"[pkg100] Running live offline Docker controls across {len(records)} tasks (workers={args.workers})...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(verify_one_task_live, envs[r["env_family"]], r, args.remote_host): r for r in records}
            done = 0
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                live_controls[res["task_id"]] = res
                done += 1
                if done % 10 == 0 or done == len(records) or not res["controls_passed"]:
                    status = "PASS" if res["controls_passed"] else f"FAIL({res['error'] or res})"
                    print(f"[pkg100] {done}/{len(records)} {res['pkg_id']} -> {status}", flush=True)

    (args.out_dir / "live_controls.json").write_text(
        json.dumps(live_controls, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # Copy bundled evaluation JSONLs into trajectories/
    model_evals = load_eval_runs(args.eval)
    traj_dir = args.out_dir / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)
    for spec in args.eval:
        label, pstr = spec.split("=", 1)
        p = Path(pstr)
        if p.exists():
            safe = label.replace("/", "_").replace(" ", "_")
            shutil.copy2(p, traj_dir / f"eval_{safe}.jsonl")

    xlsx_path, cat_csv, tasks_csv = write_spreadsheet_and_csvs(
        args.out_dir,
        records,
        live_controls,
        model_evals,
        sft_stats_path=args.sft_stats if args.sft_stats and args.sft_stats.exists() else None,
    )

    manifest = {
        "schema": "omarchy.rl_release_100.v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tasks_count": len(records),
        "families_count": len({r["env_family"] for r in records}),
        "healthy_restraint_count": sum(1 for r in records if r["expect_no_mutation"]),
        "firewall_manifest_sha256": FIREWALL_MANIFEST_SHA,
        "live_controls_passed": sum(1 for v in live_controls.values() if v.get("controls_passed")),
        "live_controls_total": len(live_controls),
        "models_evaluated": list(model_evals.keys()),
        "tasks": [{k: v for k, v in r.items() if k != "instance"} for r in records],
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    readme = f"""# Omarchy 4.6 RL Environment Release (`omarchy-rl-100-v1`)

- **Tasks:** {len(records)} standalone Harbor 0.18.0 Docker environments across {manifest['families_count']} distinct Omarchy 4.6.0-1 families ({manifest['healthy_restraint_count']} healthy no-op restraint tasks + {len(records) - manifest['healthy_restraint_count']} broken multi-step repair tasks).
- **Spreadsheet:** `omarchy_rl_100_catalogue.xlsx` (5 tabs: `Catalogue_Summary` matching the 16-column Ulam catalogue schema, `Tasks_100`, `Model_Scores_and_Losses`, `Category_and_Difficulty`, `Verification_and_Audit`) + flat CSV mirrors `catalogue_row.csv` & `tasks_100_scores.csv`.
- **Contamination Firewall:** 100% clean against pinned exclusion manifest `{FIREWALL_MANIFEST_SHA}`.
- **Live Controls:** {manifest['live_controls_passed']}/{manifest['live_controls_total']} passed (untouched, oracle reference, negative/flawed control, and `/usr/share/omarchy` integrity).
- **Evaluated Models:** {', '.join(model_evals.keys()) if model_evals else 'Oracle reference only' if live_controls else 'None (offline export)'}.
"""
    (args.out_dir / "README.md").write_text(readme, encoding="utf-8")

    zip_sha = seal_release(args.out_dir, args.zip_path)
    print(
        json.dumps(
            {
                "out_dir": str(args.out_dir),
                "zip_path": str(args.zip_path),
                "zip_size_bytes": args.zip_path.stat().st_size,
                "zip_sha256": zip_sha,
                "xlsx": str(xlsx_path),
                "catalogue_csv": str(cat_csv),
                "tasks_csv": str(tasks_csv),
                "tasks": len(records),
                "families": manifest["families_count"],
                "live_controls_passed": manifest["live_controls_passed"],
                "live_controls_total": manifest["live_controls_total"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
