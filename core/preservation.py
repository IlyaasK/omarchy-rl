"""Whole-user-tree preservation checks shared by RL and Harbor verifiers."""

from __future__ import annotations

from typing import Any, Iterable

from .types import TaskInstance

HOME = "/home/omarchy"


def _items(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple, set)):
        return [item for item in value if isinstance(item, str)]
    return []


def allowed_mutations(task: TaskInstance) -> tuple[set[str], list[str]]:
    """Declared editable files and allowed path prefixes for this episode."""
    meta, allowed, prefixes = task.metadata or {}, set(), []

    def add(raw: Any, prefix: bool = False) -> None:
        if not isinstance(raw, str) or not raw.strip():
            return
        p = raw.strip()
        if not p.startswith("/"):
            p = f"{HOME}/{p.removeprefix('~/')}"
        if prefix or p.endswith("/"):
            prefixes.append(p.rstrip("/"))
        else:
            allowed.add(p)

    for key in task.reference_files:
        add(key)
    for key in ("editable", "mutable", "allowed_mutations", "allow_mutations"):
        for item in _items(meta.get(key)):
            add(item)
    for key in ("allowed_prefixes", "mutable_prefixes", "allow_prefixes"):
        for item in _items(meta.get(key)):
            add(item, True)
    return allowed, prefixes


def _under(path: str, prefix: str) -> bool:
    prefix = prefix.rstrip("/")
    return path == prefix or path.startswith(prefix + "/")


def unexpected_changes(task: TaskInstance, changed: Iterable[str]) -> list[str]:
    """Return changed user-tree paths not justified by the episode contract."""
    allowed, prefixes = allowed_mutations(task)
    bad = []
    for path in sorted({p for p in changed if isinstance(p, str)}):
        if path == HOME or path in allowed:
            continue
        if any(_under(path, pre) for pre in prefixes):
            continue
        if any(_under(item, path) for item in allowed):
            continue
        if any(_under(pre, path) for pre in prefixes):
            continue
        bad.append(path)
    return bad


def whole_tree_ok(task: TaskInstance, changed: Iterable[str]) -> tuple[bool, list[str]]:
    bad = unexpected_changes(task, changed)
    return not bad, bad


def apply_whole_tree_check(
    task: TaskInstance, runner: Any, checks: dict[str, bool]
) -> tuple[bool, list[str]]:
    ok, unexpected = whole_tree_ok(task, runner.diff_user_tree())
    checks["whole_tree_preservation"] = ok
    return ok, unexpected
