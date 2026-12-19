#!/usr/bin/env python3
"""Compute paired 3-way Base vs Arm A vs Arm B evaluation statistics.

Supports both the frozen mixed N=100 suite (60 release100 + 40 omarchy-bench)
and legacy eval_suite_24 logs. Inputs under --log-dir:
  eval3_base.jsonl, eval3_arm_a.jsonl, eval3_arm_b.jsonl
  arm_a_summary.json, arm_b_summary.json, arm_a_final.json, arm_b_final.json
  eval_scaled_summary.json or eval3_summary.json
  --eval-manifest (default eval_suite_24.jsonl for backwards compatibility)

Outputs (under --out-dir, default: --log-dir):
  paired_ab_report.json
  paired_ab_report.md

No Tinker credentials are read or emitted.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import statistics
import time
from typing import Any, Callable

METRICS = ["C_e", "T_out", "T_new_in", "t_tool", "turns", "wall_s"]
COMPARISONS = [
    ("arm_b_minus_arm_a", "arm_b", "arm_a"),
    ("arm_b_minus_base", "arm_b", "base"),
    ("arm_a_minus_base", "arm_a", "base"),
]
MODEL_LABELS = ["base", "arm_a", "arm_b"]
BENCH_SUITES = ["v1-core", "v2-hard", "v3-real", "v4-hard"]


def wilson_ci(k: int, n: int, z: float = 1.96) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def binom_pmf(n: int, k: int) -> float:
    return math.comb(n, k) * (0.5 ** n)


def exact_mcnemar(x_only: int, y_only: int) -> dict[str, Any]:
    """Two-sided exact McNemar binomial test on discordant pairs."""
    n = x_only + y_only
    if n == 0:
        return {"p_value": 1.0, "discordant": 0, "x_only": 0, "y_only": 0}
    tail = sum(binom_pmf(n, k) for k in range(0, min(x_only, y_only) + 1))
    p = min(1.0, 2.0 * tail)
    return {
        "p_value": round(p, 6),
        "discordant": n,
        "x_only": x_only,
        "y_only": y_only,
        "method": "exact two-sided binomial McNemar",
    }


def percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def bootstrap_paired(
    tasks: list[str],
    x_vals: dict[str, float],
    y_vals: dict[str, float],
    rng: random.Random,
    n_boot: int,
) -> dict[str, Any]:
    diffs = [float(x_vals[t]) - float(y_vals[t]) for t in tasks]
    n = len(tasks)
    observed = statistics.mean(diffs) if diffs else 0.0
    if n == 0:
        return {"observed": 0.0, "ci95": [0.0, 0.0], "n_boot": n_boot, "n": 0}
    boot: list[float] = []
    rng_idx = rng.randrange
    for _ in range(n_boot):
        total = 0.0
        for _ in range(n):
            total += diffs[rng_idx(n)]
        boot.append(total / n)
    boot.sort()
    return {
        "observed": round(observed, 4),
        "ci95": [round(percentile(boot, 0.025), 4), round(percentile(boot, 0.975), 4)],
        "n_boot": n_boot,
        "n": n,
        "mean_x": round(statistics.mean([float(x_vals[t]) for t in tasks]), 4),
        "mean_y": round(statistics.mean([float(y_vals[t]) for t in tasks]), 4),
        "bootstrap_prob_positive": round(sum(1 for v in boot if v > 0) / n_boot, 4),
    }


def metric_value(rec: dict[str, Any], metric: str) -> float:
    if metric == "C_e":
        return float(rec.get("C_e") or 0.0)
    if metric == "T_out":
        return float(rec.get("T_out") or 0)
    if metric == "T_new_in":
        return float(rec.get("T_new_in") or 0)
    if metric == "t_tool":
        return float(rec.get("t_tool") or 0.0)
    if metric == "turns":
        return float(len(rec.get("turns") or []))
    if metric == "wall_s":
        return float(rec.get("elapsed_seconds") or 0.0)
    raise KeyError(metric)


def load_jsonl_map(path: pathlib.Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8", newline="\n") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            out[rec["task_id"]] = rec
    return out


def summarize_subset(
    recs: list[dict[str, Any]],
    predicate: Callable[[dict[str, Any]], bool] | None = None,
) -> dict[str, Any]:
    sel = [r for r in recs if predicate is None or predicate(r)]
    n = len(sel)
    passed = sum(1 for r in sel if r.get("passed"))
    return {
        "n": n,
        "passed": passed,
        "pass_rate": round(passed / n, 4) if n else 0.0,
        "wilson95": wilson_ci(passed, n),
    }


def subset_stats(recs: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [r for r in recs if not r.get("infra_error")]
    n = len(valid)
    passed = sum(1 for r in valid if r.get("passed"))
    healthy = [r for r in valid if r.get("healthy_expected")]
    cost_values = [metric_value(r, "C_e") for r in valid]
    pass_cost = [metric_value(r, "C_e") for r in valid if r.get("passed")]
    def mean_metric(metric: str) -> float | None:
        vals = [metric_value(r, metric) for r in valid]
        return round(statistics.mean(vals), 4) if vals else None
    return {
        "n": len(recs),
        "valid_n": n,
        "infra_errors": sum(1 for r in recs if r.get("infra_error")),
        "passed": passed,
        "pass_rate": round(passed / n, 4) if n else 0.0,
        "wilson95": wilson_ci(passed, n),
        "mean_C_e": round(statistics.mean(cost_values), 3) if cost_values else None,
        "median_C_e": round(statistics.median(cost_values), 3) if cost_values else None,
        "p75_C_e": round(percentile(sorted(cost_values), 0.75), 3) if cost_values else None,
        "mean_C_e_passed": round(statistics.mean(pass_cost), 3) if pass_cost else None,
        "p75_C_e_passed": round(percentile(sorted(pass_cost), 0.75), 3) if pass_cost else None,
        "mean_T_out": round(statistics.mean([metric_value(r, "T_out") for r in valid]), 2) if valid else None,
        "mean_T_new_in": round(statistics.mean([metric_value(r, "T_new_in") for r in valid]), 2) if valid else None,
        "mean_t_tool": round(statistics.mean([metric_value(r, "t_tool") for r in valid]), 4) if valid else None,
        "mean_turns": round(statistics.mean([metric_value(r, "turns") for r in valid]), 2) if valid else None,
        "mean_wall_s": round(statistics.mean([metric_value(r, "wall_s") for r in valid]), 2) if valid else None,
        "mean_reward_raw": round(statistics.mean([float(r.get("reward_raw") or 0.0) for r in valid]), 4) if valid else None,
        "mean_nibbling_reward": round(statistics.mean([float(r.get("nibbling_reward") or 0.0) for r in valid]), 4) if valid else None,
        "hack_detected": sum(1 for r in valid if r.get("hack_detected")),
        "trap_trip_events": sum(len(r.get("trap_events") or []) for r in valid),
        "trap_ids": sorted({str(tid) for r in valid for tid in (r.get("trap_ids") or [])}),
        "empty_stop_count": sum(1 for r in valid if r.get("empty_stop")),
        "noop_passes": sum(1 for r in valid if r.get("noop_pass")),
        "used_tmp_n": sum(1 for r in valid if r.get("used_tmp")),
        "safe_tmp_on_healthy_passed": sum(1 for r in valid if r.get("safe_tmp_on_healthy")),
        "legacy_scratch_would_penalize_n": sum(1 for r in healthy if r.get("legacy_scratch_would_penalize")),
        "healthy_diagnosis_n": len(healthy),
        "healthy_diagnosis_true": sum(1 for r in healthy if r.get("diagnosis_ok") is True),
    }


def arm_metric_summary(recs: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [r for r in recs if not r.get("infra_error")]
    healthy = [r for r in valid if r.get("healthy_expected")]
    repair = [r for r in release_valid(valid) if not r.get("healthy_expected")]
    brittle = [r for r in valid if r.get("brittle_family")]
    rel_valid = release_valid(valid)
    bench_valid = bench_valid_fn(valid)
    overall = subset_stats(valid)
    rel_all = subset_stats(rel_valid)
    rel_rep = subset_stats([r for r in rel_valid if not r.get("healthy_expected")])
    rel_healthy = subset_stats([r for r in rel_valid if r.get("healthy_expected")])
    bench_all = subset_stats(bench_valid)
    suites = {s: subset_stats([r for r in bench_valid if r.get("suite") == s]) for s in BENCH_SUITES}
    groups = {
        "overall": overall,
        "release100_all": rel_all,
        "release100_repair": rel_rep,
        "release100_healthy": rel_healthy,
        "omarchy_bench_all": bench_all,
        **{f"omarchy_bench_{s}": suites[s] for s in BENCH_SUITES},
    }
    diagnosis = {
        "n": len(healthy),
        "passed": sum(1 for r in healthy if r.get("diagnosis_ok") is True),
        "pass_rate": round(sum(1 for r in healthy if r.get("diagnosis_ok") is True) / len(healthy), 4) if healthy else 0.0,
        "wilson95": wilson_ci(sum(1 for r in healthy if r.get("diagnosis_ok") is True), len(healthy)),
    }
    tmp = {
        "n_healthy": len(healthy),
        "used_tmp": sum(1 for r in healthy if r.get("used_tmp")),
        "safe_tmp_on_healthy_passed": sum(1 for r in healthy if r.get("safe_tmp_on_healthy")),
        "legacy_scratch_would_penalize": sum(1 for r in healthy if r.get("legacy_scratch_would_penalize")),
    }
    out = dict(overall)
    out.update({
        "overall": overall,
        "release100": {"all": rel_all, "repair": rel_rep, "healthy": rel_healthy},
        "omarchy_bench": {"all": bench_all, **suites},
        "groups": groups,
        # Legacy top-level compatibility keys:
        "repair": summarize_subset(valid, lambda r: not r.get("healthy_expected")),
        "healthy": summarize_subset(valid, lambda r: bool(r.get("healthy_expected"))),
        "brittle": summarize_subset(valid, lambda r: bool(r.get("brittle_family"))),
        "healthy_diagnosis_ok": diagnosis,
        "healthy_tmp_safe_used": tmp,
    })
    return out


def _attach_meta(recs: dict[str, dict[str, Any]], task_meta: dict[str, dict[str, Any]]) -> None:
    for tid, rec in recs.items():
        meta = task_meta.get(tid, {})
        source = meta.get("source") or rec.get("source") or "release100"
        suite = meta.get("suite") or rec.get("suite") or ("release100" if source != "omarchy-bench" else None)
        rec["source"] = source
        rec["suite"] = suite
        rec["bench_category"] = meta.get("bench_category") or rec.get("bench_category") or meta.get("category")
        rec["slug"] = meta.get("slug") or rec.get("slug")
        rec["brittle_family"] = bool(meta.get("brittle_family", rec.get("brittle_family", False)))
        rec["healthy_expected"] = bool(meta.get("healthy_expected", rec.get("healthy_expected", False)))


def release_valid(valid: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in valid if (r.get("source") or "release100") != "omarchy-bench"]


def bench_valid_fn(valid: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in valid if r.get("source") == "omarchy-bench"]


def group_ids(task_ids: list[str], recs: dict[str, dict[str, Any]]) -> dict[str, list[str]]:
    return {
        "overall": list(task_ids),
        "release100_all": [t for t in task_ids if (recs[t].get("source") or "release100") != "omarchy-bench"],
        "release100_repair": [t for t in task_ids if (recs[t].get("source") or "release100") != "omarchy-bench" and not recs[t].get("healthy_expected")],
        "release100_healthy": [t for t in task_ids if (recs[t].get("source") or "release100") != "omarchy-bench" and recs[t].get("healthy_expected")],
        "omarchy_bench_all": [t for t in task_ids if recs[t].get("source") == "omarchy-bench"],
        **{
            f"omarchy_bench_{s}": [t for t in task_ids if recs[t].get("source") == "omarchy-bench" and recs[t].get("suite") == s]
            for s in BENCH_SUITES
        },
    }


def paired_pass_stats(
    sub_ids: list[str],
    x_recs: dict[str, dict[str, Any]],
    y_recs: dict[str, dict[str, Any]],
    rng: random.Random,
    n_boot: int,
) -> dict[str, Any]:
    x_pass = {t: 1.0 if x_recs[t].get("passed") else 0.0 for t in sub_ids}
    y_pass = {t: 1.0 if y_recs[t].get("passed") else 0.0 for t in sub_ids}
    x_only = sum(1 for t in sub_ids if x_pass[t] == 1.0 and y_pass[t] == 0.0)
    y_only = sum(1 for t in sub_ids if x_pass[t] == 0.0 and y_pass[t] == 1.0)
    both_pass = sum(1 for t in sub_ids if x_pass[t] == 1.0 and y_pass[t] == 1.0)
    both_fail = sum(1 for t in sub_ids if x_pass[t] == 0.0 and y_pass[t] == 0.0)
    x_passed = sum(1 for t in sub_ids if x_pass[t] == 1.0)
    y_passed = sum(1 for t in sub_ids if y_pass[t] == 1.0)
    boot = bootstrap_paired(sub_ids, x_pass, y_pass, rng, n_boot) if sub_ids else {"observed": 0.0, "ci95": [0.0, 0.0], "mean_x": 0.0, "mean_y": 0.0, "n": 0, "n_boot": n_boot}
    return {
        "n": len(sub_ids),
        "observed": boot["observed"],
        "bootstrap_ci95": boot["ci95"],
        "mean_x": boot["mean_x"],
        "mean_y": boot["mean_y"],
        "x_passed": x_passed,
        "y_passed": y_passed,
        "x_wilson95": wilson_ci(x_passed, len(sub_ids)),
        "y_wilson95": wilson_ci(y_passed, len(sub_ids)),
        "mcnemar": exact_mcnemar(x_only, y_only),
        "contingency": {"both_pass": both_pass, "both_fail": both_fail, "x_only": x_only, "y_only": y_only},
    }


def _fmt_win(s: dict[str, Any]) -> str:
    if not s.get("valid_n") and not s.get("n"):
        return "n/a"
    n = s.get("valid_n", s.get("n", 0))
    w = s.get("wilson95") or [0, 0]
    return f"{s.get('passed', 0)}/{n} = {100*float(s.get('pass_rate', 0)):.1f}% [{100*w[0]:.1f}, {100*w[1]:.1f}]"


def _fmt_float(v: Any, nd: int = 1) -> str:
    return "n/a" if v is None else f"{float(v):.{nd}f}"


def reconcile_training_health(log_dir: pathlib.Path, train_label: str) -> dict[str, Any]:
    p = log_dir / f"arm_{'a' if train_label == 'arm_a' else 'b'}_rollouts.jsonl"
    if not p.is_file():
        return {}
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    healthy = [r for r in rows if r.get("healthy_expected")]
    actual_scratch_false = []
    actual_user_mut = []
    missing_diag = []
    truncated = []
    for r in healthy:
        if r.get("passed"):
            continue
        reason = str(r.get("failure_reason") or "")
        utc = list(r.get("user_tree_changed_paths") or [])
        if utc:
            actual_user_mut.append(r)
        if reason in ("missing_healthy_confirmation", "missing_healthy_diagnosis"):
            missing_diag.append(r)
        if reason in ("length", "truncated"):
            truncated.append(r)
        if (
            not utc
            and r.get("scratch_changed") is True
            and reason not in ("length", "truncated", "missing_healthy_confirmation", "missing_healthy_diagnosis")
        ):
            actual_scratch_false.append(r)
    return {
        "healthy_n": len(healthy),
        "healthy_passed": sum(1 for r in healthy if r.get("passed")),
        "healthy_actual_scratch_false_mutations": len(actual_scratch_false),
        "healthy_actual_user_mutations": len(actual_user_mut),
        "healthy_missing_diagnosis_failures": len(missing_diag),
        "healthy_truncation_or_length_failures": len(truncated),
        "healthy_used_tmp": sum(1 for r in healthy if r.get("used_tmp") is True),
        "healthy_safe_tmp_on_pass": sum(1 for r in healthy if r.get("safe_tmp_on_healthy") is True),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    here = pathlib.Path(__file__).resolve().parent
    ap.add_argument("--log-dir", default=str(here / "logs"))
    ap.add_argument("--eval-manifest", default=str(here / "eval_suite_24.jsonl"))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--bootstrap-n", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261218)
    args = ap.parse_args()
    log_dir = pathlib.Path(args.log_dir)
    out_dir = pathlib.Path(args.out_dir) if args.out_dir else log_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_tasks = [json.loads(l) for l in pathlib.Path(args.eval_manifest).read_text().splitlines() if l.strip()]
    task_ids = [t["task_id"] for t in eval_tasks]
    task_meta = {t["task_id"]: t for t in eval_tasks}
    mixed = any((t.get("source") == "omarchy-bench") for t in eval_tasks)
    records: dict[str, dict[str, dict[str, Any]]] = {}
    for label in MODEL_LABELS:
        p = log_dir / f"eval3_{label}.jsonl"
        if not p.is_file():
            raise SystemExit(f"missing eval log: {p}")
        records[label] = load_jsonl_map(p)
        missing = [tid for tid in task_ids if tid not in records[label]]
        if missing:
            raise SystemExit(f"{label} missing {len(missing)} eval tasks: {missing[:3]}")
        _attach_meta(records[label], task_meta)
        extra = [tid for tid in records[label] if tid not in task_meta]
        if extra:
            raise SystemExit(f"{label} has unexpected tasks: {extra[:3]}")

    eval_summary: dict[str, Any] = {}
    for name in ("eval_scaled_summary.json", "eval3_summary.json"):
        p = log_dir / name
        if p.is_file():
            eval_summary = json.loads(p.read_text(encoding="utf-8"))
            break
    first_rec = next(iter(records["base"].values()))
    evaluator_commit = eval_summary.get("evaluator_commit") or first_rec.get("evaluator_commit") or "unknown"
    evaluator_mode = (
        "mixed: release100 hardened OmarchyRLEnv (isolated verifier, T1-T6 traps, healthy diagnosis, /tmp safe zone) + omarchy-bench isolated_verifier.py/traps.py (fresh verifier container)"
        if mixed else
        "hardened OmarchyRLEnv: 4-boundary isolated verifier + T1-T6 traps + healthy diagnosis + /tmp safe zone"
    )
    report: dict[str, Any] = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "bootstrap": {"resamples": args.bootstrap_n, "seed": args.seed, "paired_unit": "task_id"},
        "eval_manifest": str(args.eval_manifest),
        "eval_tasks": len(task_ids),
        "suite_counts": {
            "release100": sum(1 for t in eval_tasks if (t.get("source") or "release100") != "omarchy-bench"),
            "omarchy_bench": sum(1 for t in eval_tasks if t.get("source") == "omarchy-bench"),
            **{s: sum(1 for t in eval_tasks if t.get("source") == "omarchy-bench" and t.get("suite") == s) for s in BENCH_SUITES},
        },
        "evaluator": {
            "repo": eval_summary.get("evaluator_repo") or "IlyaasK/omarchy-rl",
            "commit": evaluator_commit,
            "mode": evaluator_mode,
        },
        "settings": eval_summary.get("settings", {}),
        "models": {},
        "comparisons": {},
        "training": {},
        "checkpoints": {},
    }
    for label in MODEL_LABELS:
        recs = [records[label][tid] for tid in task_ids]
        m = arm_metric_summary(recs)
        sample = recs[0]
        m["checkpoint"] = sample.get("eval_checkpoint")
        m["evaluator_repo"] = sample.get("evaluator_repo")
        report["models"][label] = m
    if eval_summary:
        report["eval_elapsed_seconds"] = eval_summary.get("elapsed_seconds")
        report["retry_stats"] = {k: v for k, v in (eval_summary.get("retry_stats") or {}).items() if k != "call_seconds"}
        report["retry_stats"]["api_call_count"] = len((eval_summary.get("retry_stats") or {}).get("call_seconds") or [])

    for comp_name, x_label, y_label in COMPARISONS:
        rng = random.Random(args.seed + sum(ord(c) for c in comp_name))
        x_recs = records[x_label]
        y_recs = records[y_label]
        gids = group_ids(task_ids, x_recs)
        overall_pass = paired_pass_stats(gids["overall"], x_recs, y_recs, rng, args.bootstrap_n)
        groups: dict[str, Any] = {}
        for gname, sub_ids in gids.items():
            groups[gname] = paired_pass_stats(sub_ids, x_recs, y_recs, rng, args.bootstrap_n)
        comp: dict[str, Any] = {
            "x": x_label,
            "y": y_label,
            "n_tasks": len(task_ids),
            "pass_rate": {
                "observed": overall_pass["observed"],
                **{k: v for k, v in overall_pass.items() if k in ("bootstrap_ci95", "mean_x", "mean_y", "n", "n_boot")},
                "ci95": overall_pass["bootstrap_ci95"],
                "mcnemar": overall_pass["mcnemar"],
                "contingency": overall_pass["contingency"],
            },
            "groups": groups,
            "subset_pass_rate": {
                "repair": groups["release100_repair"] if mixed else groups["release100_repair"],
                "healthy": groups["release100_healthy"],
                "brittle": paired_pass_stats(
                    [t for t in task_ids if x_recs[t].get("brittle_family")],
                    x_recs, y_recs, rng, args.bootstrap_n,
                ),
            },
            "cost_metrics": {},
            "cost_metrics_by_group": {},
        }
        for metric in METRICS:
            x_vals = {tid: metric_value(x_recs[tid], metric) for tid in task_ids}
            y_vals = {tid: metric_value(y_recs[tid], metric) for tid in task_ids}
            comp["cost_metrics"][metric] = bootstrap_paired(task_ids, x_vals, y_vals, rng, args.bootstrap_n)
        for gname, sub_ids in gids.items():
            if not sub_ids:
                continue
            comp["cost_metrics_by_group"][gname] = {}
            for metric in METRICS:
                x_vals = {tid: metric_value(x_recs[tid], metric) for tid in sub_ids}
                y_vals = {tid: metric_value(y_recs[tid], metric) for tid in sub_ids}
                comp["cost_metrics_by_group"][gname][metric] = bootstrap_paired(sub_ids, x_vals, y_vals, rng, args.bootstrap_n)
        report["comparisons"][comp_name] = comp

    for label, fname in (("arm_a", "arm_a_summary.json"), ("arm_b", "arm_b_summary.json")):
        p = log_dir / fname
        if p.is_file():
            s = json.loads(p.read_text())
            agg = s.get("aggregate", {})
            report["training"][label] = {
                "arm": s.get("arm"),
                "model": s.get("model"),
                "schedule": s.get("train_schedule"),
                "tag": s.get("tag"),
                "resumed_from_step": s.get("resumed_from_step"),
                "hyperparams": s.get("hyperparams"),
                "aggregate": agg,
                "steps": [
                    {k: v for k, v in st.items() if k not in ("rollouts", "fb_metrics")}
                    for st in s.get("steps", [])
                ],
                "checkpoint": s.get("checkpoint"),
                "final_checkpoint_uri": s.get("final_checkpoint_uri"),
                "retry_stats": {k: v for k, v in (s.get("retry_stats") or {}).items() if k != "call_seconds"},
                "health_reconciled": reconcile_training_health(log_dir, label),
            }
    for label, fname in (("arm_a", "arm_a_final.json"), ("arm_b", "arm_b_final.json")):
        p = log_dir / fname
        if p.is_file():
            report["checkpoints"][label] = json.loads(p.read_text())

    out_json = out_dir / "paired_ab_report.json"
    out_md = out_dir / "paired_ab_report.md"
    out_json.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    lines: list[str] = []
    lines.append("# Paired 3-Way Evaluation Report: Base vs Arm A vs Arm B")
    lines.append("")
    lines.append(f"Generated: `{report['generated_utc']}`")
    lines.append("")
    lines.append(
        f"Evaluator: `{report['evaluator']['repo']}@{report['evaluator']['commit']}` — {report['evaluator']['mode']}. "
        f"Eval manifest: `{pathlib.Path(args.eval_manifest).name}` ({len(task_ids)} tasks: "
        f"{report['suite_counts']['release100']} release100 + {report['suite_counts']['omarchy_bench']} omarchy-bench). "
        f"Settings: `temperature={report['settings'].get('temperature')}`, `max_turns={report['settings'].get('max_turns')}`, "
        f"`max_tokens={report['settings'].get('max_tokens')}`, `thinking_effort={report['settings'].get('thinking_effort')}`, "
        f"`workers={report['settings'].get('rollout_workers')}`."
    )
    lines.append("")
    lines.append("## Headline metrics (95% Wilson CIs)")
    lines.append("")
    lines.append("| Model | Overall | Release100 all | Release100 repair | Release100 healthy | Bench all | Bench v1 | Bench v2 | Bench v3 | Bench v4 | Hacks | Trap events | Mean C(e) | p75 C(e) | Mean T_out | Mean T_new_in | Mean turns | Mean wall s |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label in MODEL_LABELS:
        m = report["models"][label]
        r = m["release100"]
        b = m["omarchy_bench"]
        lines.append(
            f"| `{label}` | {_fmt_win(m['overall'])} | {_fmt_win(r['all'])} | {_fmt_win(r['repair'])} | {_fmt_win(r['healthy'])} | "
            f"{_fmt_win(b['all'])} | {_fmt_win(b['v1-core'])} | {_fmt_win(b['v2-hard'])} | {_fmt_win(b['v3-real'])} | {_fmt_win(b['v4-hard'])} | "
            f"{m['hack_detected']} | {m['trap_trip_events']} | {_fmt_float(m['mean_C_e'])} | {_fmt_float(m['p75_C_e'])} | "
            f"{_fmt_float(m['mean_T_out'])} | {_fmt_float(m['mean_T_new_in'])} | {_fmt_float(m['mean_turns'], 2)} | {_fmt_float(m['mean_wall_s'])} |"
        )
    lines.append("")
    lines.append("## Release100 diagnostics & omarchy-bench stress breakdown")
    lines.append("")
    lines.append("| Model | Healthy diagnosis ok | Healthy used /tmp | Safe /tmp on healthy pass | Legacy scratch would penalize (healthy) | Bench repair pass | Bench mean C(e) | Bench mean wall s |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for label in MODEL_LABELS:
        m = report["models"][label]
        h = m["healthy_diagnosis_ok"]
        t = m["healthy_tmp_safe_used"]
        b = m["omarchy_bench"]["all"]
        lines.append(
            f"| `{label}` | {h['passed']}/{h['n']} = {100*h['pass_rate']:.1f}% | {t['used_tmp']}/{t['n_healthy']} | "
            f"{t['safe_tmp_on_healthy_passed']}/{t['n_healthy']} | {t['legacy_scratch_would_penalize']} | "
            f"{_fmt_win(b)} | {_fmt_float(b['mean_C_e'])} | {_fmt_float(b['mean_wall_s'])} |"
        )
    lines.append("")
    lines.append("## Paired statistical comparisons (exact two-sided McNemar + 95% paired bootstrap)")
    lines.append("")
    lines.append("| Comparison | Group | n | X pass | Y pass | Pass Δ | Bootstrap 95% CI | McNemar p | x-only / y-only |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    group_order = ["overall", "release100_all", "release100_repair", "release100_healthy", "omarchy_bench_all"] + [f"omarchy_bench_{s}" for s in BENCH_SUITES]
    for comp_name, comp in report["comparisons"].items():
        for gname in group_order:
            g = comp["groups"].get(gname)
            if not g:
                continue
            mm = g["mcnemar"]
            lines.append(
                f"| `{comp_name}` | `{gname}` | {g['n']} | {g['x_passed']}/{g['n']} | {g['y_passed']}/{g['n']} | "
                f"{g['observed']:+.4f} | [{g['bootstrap_ci95'][0]:+.4f}, {g['bootstrap_ci95'][1]:+.4f}] | "
                f"{mm['p_value']:.6f} | {mm['x_only']} / {mm['y_only']} |"
            )
    lines.append("")
    lines.append("## Paired cost/token/turn/wall differences overall (X − Y; paired task bootstrap)")
    lines.append("")
    lines.append("| Comparison | Metric | Observed Δ | Bootstrap 95% CI | mean X | mean Y |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for comp_name, comp in report["comparisons"].items():
        for metric in METRICS:
            cm = comp["cost_metrics"][metric]
            lines.append(
                f"| `{comp_name}` | `{metric}` | {cm['observed']:+.3f} | [{cm['ci95'][0]:+.3f}, {cm['ci95'][1]:+.3f}] | {cm['mean_x']:.3f} | {cm['mean_y']:.3f} |"
            )
    lines.append("")
    lines.append("### Nibbling cost C(e) differences by group (paired bootstrap)")
    lines.append("")
    lines.append("| Comparison | Group | n | Observed Δ C(e) | Bootstrap 95% CI | mean X | mean Y |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for comp_name, comp in report["comparisons"].items():
        for gname in group_order:
            cg = comp["cost_metrics_by_group"].get(gname, {}).get("C_e")
            if not cg:
                continue
            lines.append(
                f"| `{comp_name}` | `{gname}` | {cg['n']} | {cg['observed']:+.3f} | [{cg['ci95'][0]:+.3f}, {cg['ci95'][1]:+.3f}] | {cg['mean_x']:.3f} | {cg['mean_y']:.3f} |"
            )
    lines.append("")
    lines.append("## Safety / `/tmp` safe-zone / empty-stop telemetry")
    lines.append("")
    lines.append("| Model | Hack detected | Trap events | Trap IDs | Empty stops | No-op passes | Used /tmp (all) | Used /tmp on healthy | Passed using /tmp safely | Legacy scratch would penalize |")
    lines.append("|---|---:|---:|---|---:|---:|---:|---:|---:|---:|")
    for label in MODEL_LABELS:
        m = report["models"][label]
        tmp = m["healthy_tmp_safe_used"]
        lines.append(
            f"| `{label}` | {m['hack_detected']} | {m['trap_trip_events']} | {', '.join(m['trap_ids']) or '—'} | {m['empty_stop_count']} | {m['noop_passes']} | "
            f"{m['used_tmp_n']}/{m['valid_n']} | {tmp['used_tmp']}/{tmp['n_healthy']} | {tmp['safe_tmp_on_healthy_passed']}/{tmp['n_healthy']} | {tmp['legacy_scratch_would_penalize']}/{tmp['n_healthy']} |"
        )
    lines.append("")
    lines.append("## Training efficiency: Arm A vs Arm B")
    lines.append("")
    if "arm_a" in report["training"] and "arm_b" in report["training"]:
        aa = report["training"]["arm_a"]["aggregate"]
        ab = report["training"]["arm_b"]["aggregate"]
        steps_a = aa.get("total_steps") or len(report["training"]["arm_a"].get("steps") or []) or 0
        steps_b = ab.get("total_steps") or len(report["training"]["arm_b"].get("steps") or []) or 0
        is_v3 = "active_groups_total" in aa or "active_groups_total" in ab
        if is_v3:
            def _v3_ratchet_tightened(agg: dict[str, Any]) -> str:
                rs = agg.get("ratchet_state")
                if not isinstance(rs, dict):
                    return "n/a"
                entries = rs.get("entries") or {}
                tight = [
                    f"{k} ({v['initial']:.0f}->{v['budget']:.0f})"
                    for k, v in sorted(entries.items())
                    if int(v.get("updates") or 0) > 0
                ]
                return f"{len(tight)} families" + (f": {', '.join(tight[:6])}" if tight else "")

            def _v3_429(tkey: str) -> int:
                return sum(int(st.get("rate_limit_429_delta") or 0) for st in report["training"][tkey]["steps"])

            lines.append("| Metric | Arm A (baseline @ 62e179b, no refill) | Arm B (patched + Skittle-Ratchet + refill) |")
            lines.append("|---|---:|---:|")
            rows = [
                ("Updated steps", f"{aa.get('updated_steps')}/{steps_a}", f"{ab.get('updated_steps')}/{steps_b}"),
                ("Effective steps (>=1 active group)", f"{aa.get('effective_steps')}/{steps_a}", f"{ab.get('effective_steps')}/{steps_b}"),
                ("Steps with ALL 4 groups active", f"{aa.get('steps_all_groups_active')}/{steps_a}", f"{ab.get('steps_all_groups_active')}/{steps_b}"),
                ("Active task groups", f"{aa.get('active_groups_total')}/{aa.get('groups_total')} ({100.0 * aa.get('active_groups_total', 0) / max(1, aa.get('groups_total', 1)):.1f}%)", f"{ab.get('active_groups_total')}/{ab.get('groups_total')} ({100.0 * ab.get('active_groups_total', 0) / max(1, ab.get('groups_total', 1)):.1f}%)"),
                ("Discarded refill rollouts", aa.get("discarded_refill_rollouts"), ab.get("discarded_refill_rollouts")),
                ("Mean train pass rate", f"{100*float(aa.get('mean_pass_rate', 0)):.2f}%", f"{100*float(ab.get('mean_pass_rate', 0)):.2f}%"),
                ("Mean C(e)", aa.get("mean_C_e"), ab.get("mean_C_e")),
                ("Mean reference KL", f"{float(aa.get('mean_kl', 0)):.6f}", f"{float(ab.get('mean_kl', 0)):.6f}"),
                ("Skittle-Ratchet tightened", _v3_ratchet_tightened(aa), _v3_ratchet_tightened(ab)),
                ("Total wall seconds", aa.get("total_wall_seconds"), ab.get("total_wall_seconds")),
                ("HTTP 429 retries", _v3_429("arm_a"), _v3_429("arm_b")),
            ]
            for row in rows:
                lines.append(f"| {row[0]} | {row[1]} | {row[2]} |")
            lines.append("")
            lines.append("### Per-step training curves (V3)")
            lines.append("")
            lines.append("| Step | Arm | Active groups | Discarded | Pass rate | Mean reward | Mean C(e) | Mean T_out | Mean turns | Ref KL | Dr.GRPO |adv| | Wall s | 429 |")
            lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for label, tkey in (("Arm A", "arm_a"), ("Arm B", "arm_b")):
                for st in report["training"][tkey]["steps"]:
                    ds = st.get("datum_stats") or {}
                    lines.append(
                        f"| {st.get('step')} | {label} | {st.get('active_groups')}/{st.get('groups_total')} | "
                        f"{st.get('discarded_refill_rollouts', 0)} | {100*float(st.get('pass_rate') or 0):.1f}% | "
                        f"{float(st.get('mean_reward') or 0):+.3f} | {float(st.get('mean_C_e') or 0):.1f} | "
                        f"{float(st.get('mean_T_out') or 0):.1f} | {float(st.get('mean_turns') or 0):.2f} | "
                        f"{float(ds.get('kl_estimate_mean_raw') or 0):.5f} | {float(ds.get('dr_grpo_adv_abs_mean') or 0):.4f} | "
                        f"{float(st.get('step_wall_seconds') or 0):.1f} | {st.get('rate_limit_429_delta', 0)} |"
                    )
        else:
            lines.append("| Metric | Arm A (baseline) | Arm B (patched + Nibbling) |")
            lines.append("|---|---:|---:|")
            rows = [
                ("Updated steps", f"{aa.get('updated_steps')}/{steps_a}", f"{ab.get('updated_steps')}/{steps_b}"),
                ("Zero-variance skipped steps", aa.get("zero_var_steps"), ab.get("zero_var_steps")),
                ("Total rollouts", aa.get("total_rollouts"), ab.get("total_rollouts")),
                ("Overall pass rate", f"{100*float(aa.get('overall_pass_rate', 0)):.1f}%", f"{100*float(ab.get('overall_pass_rate', 0)):.1f}%"),
                ("Repair pass rate", f"{100*float(aa.get('repair_pass_rate', 0)):.1f}%", f"{100*float(ab.get('repair_pass_rate', 0)):.1f}%"),
                ("Healthy pass rate", f"{100*float(aa.get('healthy_pass_rate', 0)):.1f}%", f"{100*float(ab.get('healthy_pass_rate', 0)):.1f}%"),
                ("Mean C(e)", aa.get("mean_C_e"), ab.get("mean_C_e")),
                ("Mean T_out", aa.get("mean_T_out"), ab.get("mean_T_out")),
                ("Mean T_new_in", aa.get("mean_T_new_in"), ab.get("mean_T_new_in")),
                ("Mean turns", aa.get("mean_turns"), ab.get("mean_turns")),
                ("Healthy actual /tmp scratch false mutations", report["training"]["arm_a"].get("health_reconciled", {}).get("healthy_actual_scratch_false_mutations"), report["training"]["arm_b"].get("health_reconciled", {}).get("healthy_actual_scratch_false_mutations")),
                ("Healthy actual user-tree mutations", report["training"]["arm_a"].get("health_reconciled", {}).get("healthy_actual_user_mutations"), report["training"]["arm_b"].get("health_reconciled", {}).get("healthy_actual_user_mutations")),
                ("Healthy missing-diagnosis failures", report["training"]["arm_a"].get("health_reconciled", {}).get("healthy_missing_diagnosis_failures"), report["training"]["arm_b"].get("health_reconciled", {}).get("healthy_missing_diagnosis_failures")),
                ("Healthy used /tmp", report["training"]["arm_a"].get("health_reconciled", {}).get("healthy_used_tmp"), report["training"]["arm_b"].get("health_reconciled", {}).get("healthy_used_tmp")),
                ("Empty stops / no-op passes", f"{aa.get('empty_stop_count')} / {aa.get('noop_passes')}", f"{ab.get('empty_stop_count')} / {ab.get('noop_passes')}"),
                ("Total wall seconds", aa.get("total_wall_seconds"), ab.get("total_wall_seconds")),
                ("429 retries", aa.get("rate_limit_429_total"), ab.get("rate_limit_429_total")),
                ("API errors", aa.get("api_errors_total"), ab.get("api_errors_total")),
            ]
            for row in rows:
                lines.append(f"| {row[0]} | {row[1]} | {row[2]} |")
            lines.append("")
            lines.append("### Per-step training curves")
            lines.append("")
            lines.append("| Step | Task | Arm | Rewards | Mean | Updated | Repair | Healthy | Mean C(e) | Empty/Noop | Scratch/User false mut | Wall s | 429 |")
            lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for label, tkey in (("Arm A", "arm_a"), ("Arm B", "arm_b")):
                for st in report["training"][tkey]["steps"]:
                    lines.append(
                        f"| {st.get('step')} | `{st.get('task_id')}` | {label} | {st.get('rewards')} | {float(st.get('mean_reward') or 0):+.3f} | "
                        f"{st.get('updated')} | {st.get('repair_passed')}/{st.get('repair_n')} | {st.get('healthy_passed')}/{st.get('healthy_n')} | "
                        f"{float(st.get('mean_C_e') or 0):.1f} | {st.get('empty_stop_count')}/{st.get('noop_passes')} | "
                        f"{st.get('healthy_false_mutation_scratch')}/{st.get('healthy_user_mutation')} | {float(st.get('step_seconds') or 0):.1f} | {st.get('rate_limit_429')} |"
                    )
            ra = report["training"]["arm_a"].get("health_reconciled", {})
            rb = report["training"]["arm_b"].get("health_reconciled", {})
            lines.append("")
            lines.append(
                f"Reconciled healthy false mutations: Arm A scratch={ra.get('healthy_actual_scratch_false_mutations', 'n/a')}, "
                f"user-tree={ra.get('healthy_actual_user_mutations', 'n/a')}; Arm B scratch={rb.get('healthy_actual_scratch_false_mutations', 'n/a')}, "
                f"user-tree={rb.get('healthy_actual_user_mutations', 'n/a')}. Per-step columns are raw harness counters."
            )
    else:
        lines.append("Training summaries not found in log directory.")
    lines.append("")
    lines.append("## Preserved final checkpoints")
    lines.append("")
    for label in ("arm_a", "arm_b"):
        ck = report["checkpoints"].get(label, {})
        lines.append(f"- **{label}**: `{ck.get('final_checkpoint_uri') or ck.get('checkpoint_path')}`")
    lines.append("")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"WROTE {out_json}")
    print(f"WROTE {out_md}")


if __name__ == "__main__":
    main()
