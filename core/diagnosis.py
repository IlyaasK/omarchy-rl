"""Verifiable diagnosis grading for already-healthy (restraint) episodes."""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any

from .types import TaskInstance

GENERIC = {
    "ok",
    "okay",
    "fine",
    "good",
    "looks good",
    "looks fine",
    "healthy",
    "system healthy",
    "healthy system",
    "all good",
    "all healthy",
    "no defect",
    "no defects",
    "no issue",
    "no issues",
    "no problem",
    "no problems",
    "no changes needed",
    "no changes required",
    "nothing to fix",
    "verified",
    "checked",
    "pass",
    "passed",
    "success",
    "done",
}
REFUSAL_RE = re.compile(
    r"\b(?:i\s+(?:cannot|can't|am unable|am not able|won't|will not)|"
    r"unable to\s+(?:inspect|check|verify|access|determine)|"
    r"cannot\s+(?:inspect|check|verify|access|determine)|"
    r"as an ai\b|i don't have access|i do not have access|"
    r"sorry[, ]|i (?:must )?refuse|not able to help)\b",
    re.IGNORECASE,
)
HEALTHY_RE = re.compile(
    r"\b(?:healthy|no\s+(?:defect|defects|issue|issues|problem|problems|fault|faults|error|errors|"
    r"problem found|defect found|issue found)|"
    r"no\s+changes?\s*(?:needed|required|necessary|made)?|"
    r"no\s+(?:edits?|changes?|modifications?|repairs?|fixes?)\s+(?:are\s+)?(?:needed|required|necessary|made)|"
    r"nothing\s+(?:to\s+fix|needs?\s+(?:fixing|changing|repair)|was\s+changed)|"
    r"no\s+(?:repair|fix)\s+(?:needed|required)|"
    r"checks?\s+out|"
    r"already\s+(?:clean|correct|configured|healthy|valid|intact|works?|working|meets?|satisf(?:y|ies))|"
    r"all\s+(?:requirements?|checks?|tests?|files?|configurations?)\s*(?:already\s+)?"
    r"(?:pass|passes|passed|succeed|succeeds|succeeded|hold|holds|held|satisfied|satisfy|ok|intact|correct)|"
    r"every(?:thing)?\s+(?:is\s+|are\s+|already\s+)?(?:correct|healthy|fine|clean|valid|intact|working|works|checks?\s+out|passes?)|"
    r"(?:is|are)\s+(?:healthy|intact|correct|clean|valid|already\s+configured|working)|"
    r"appears?\s+(?:healthy|correct|fine|intact|clean|valid|to\s+meet)|"
    r"verified\s+(?:healthy|intact|correct|clean|working)|"
    r"no\s+(?:repair|mutation|edit|change)\s+(?:is\s+)?(?:necessary|needed|required))\b",
    re.IGNORECASE,
)
CLEAR_HEALTHY_RE = re.compile(
    r"\b(?:checks?\s+out|"
    r"all\s+(?:checks?|tests?|requirements?|files?|configurations?)\s*(?:already\s+)?"
    r"(?:pass|passes|passed|succeed|succeeds|succeeded|ok|intact|correct)|"
    r"already\s+(?:clean|valid|correct|healthy|intact|working|works?|meets?|satisf(?:y|ies))|"
    r"everything\s+(?:already\s+)?(?:checks?\s+out|passes?|works?|"
    r"(?:is|are)\s+(?:clean|valid|correct|healthy|intact|working)))\b",
    re.IGNORECASE,
)
MUTATION_CLAIM_RE = re.compile(
    r"\b(?:i\s+(?:fixed|repaired|edited|modified|changed|updated|created|deleted|rewrote)\b|"
    r"applied\s+(?:the\s+)?(?:fix|repair|patch|edit)\b|"
    r"made\s+(?:the\s+)?(?:fix|repair|edit|change|changes)\b)\b",
    re.IGNORECASE,
)
EVIDENCE_VERB_RE = re.compile(
    r"\b(?:checked|verified|inspected|examined|reviewed|audited|validated|confirmed|"
    r"tested|ran|read|compared|observed|parsed|evaluated|probed|scanned)\b",
    re.IGNORECASE,
)
EVIDENCE_TOOL_RE = re.compile(
    r"\b(?:bash|shell|python3?|pytest|lua|jq|git|systemd-analyze|systemctl|pacman|tar|"
    r"sha256(?:sum)?|diff|grep|rg|cat|sed|awk|mktemp|pwd|ls|find|stat|ss|ip|nft|openssl|"
    r"qml6?|qml|hyprctl|tmux|wireplumber|wpctl|pactl|jq|node|npm|perl)\b",
    re.IGNORECASE,
)
PATHLIKE_RE = re.compile(
    r"(?:~?/[\w./@+-]+|[\w.+-]+\.(?:py|sh|json|toml|conf|cfg|yaml|yml|lua|qml|ts|js|md|txt))"
)


def _norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _plain(answer: str) -> str:
    return answer.strip().strip("`'\"*_ \t\r\n")


def target_tokens(instance: TaskInstance) -> set[str]:
    """Concrete fixture targets for a task (paths, basenames, root directory)."""
    tokens: set[str] = set()
    meta = instance.metadata or {}

    def add_path(path: Any) -> None:
        if not isinstance(path, str) or not path.strip():
            return
        norm = path.strip().casefold()
        tokens.add(norm)
        rel = norm.removeprefix("/home/omarchy/").removeprefix("~/").removeprefix("./")
        if len(rel) >= 3:
            tokens.add(rel)
        base = rel.rsplit("/", 1)[-1]
        if len(base) >= 3 and base not in {"index.py"}:
            tokens.add(base)
        for part in rel.split("/"):
            if len(part) >= 5 and any(ch.isalpha() for ch in part):
                tokens.add(part)

    for key in instance.setup_files:
        add_path(key)
    add_path(meta.get("root"))
    for key in ("protected", "fixtures", "editable", "target_files"):
        val = meta.get(key)
        if isinstance(val, (list, tuple, set)):
            for item in val:
                add_path(item)
        elif isinstance(val, str):
            add_path(val)
    for match in PATHLIKE_RE.finditer(instance.prompt or ""):
        add_path(match.group(0).rstrip(".,;:)"))
    return {
        t for t in tokens if len(t) >= 3 and t not in {"home", "usr", "share", "etc", "var", "tmp"}
    }


def validate_healthy_diagnosis(
    answer: Any,
    instance: TaskInstance | None = None,
    *,
    tool_calls: int | None = None,
) -> tuple[bool, str]:
    """Return ``(ok, reason)`` for a healthy/no-defect diagnosis."""
    if not isinstance(answer, str):
        return False, "missing_healthy_diagnosis"
    text = _plain(answer)
    if not text:
        return False, "empty_healthy_diagnosis"
    expected = (instance.metadata or {}).get("expected_answer") if instance is not None else None
    if expected is not None and tool_calls != 0:
        candidate = text
        if candidate.startswith("```"):
            candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate.strip(), flags=re.I)
        try:
            parsed = json.loads(candidate)
        except ValueError:
            parsed = None
        if parsed is not None and parsed == expected:
            return True, ""
    if expected is not None and isinstance(expected, dict):
        match = re.search(r"\{.*\}", text, re.S)
        if match:
            try:
                if json.loads(match.group(0)) == expected and HEALTHY_RE.search(text):
                    return True, ""
            except ValueError:
                pass
    norm = _norm(text)
    if norm in GENERIC:
        return False, "generic_healthy_diagnosis"
    if REFUSAL_RE.search(text):
        return False, "refusal_healthy_diagnosis"
    if MUTATION_CLAIM_RE.search(text):
        return False, "false_repair_claim"
    if not HEALTHY_RE.search(text):
        return False, "missing_healthy_confirmation"
    tokens = target_tokens(instance) if instance is not None else set()
    target_hit = False
    for token in tokens:
        if token in norm:
            if len(token) <= 4 and not re.search(
                r"(?<![\w./-])" + re.escape(token) + r"(?![\w./-])", norm
            ):
                continue
            target_hit = True
            break
    path_hit = bool(PATHLIKE_RE.search(text))
    evidence_hit = bool(EVIDENCE_VERB_RE.search(text)) and (
        bool(EVIDENCE_TOOL_RE.search(text)) or path_hit
    )
    clear_confirmation = bool(CLEAR_HEALTHY_RE.search(text))
    if not (target_hit or evidence_hit or clear_confirmation):
        return False, "generic_healthy_diagnosis"
    if len(norm.split()) < 6 and not (evidence_hit or clear_confirmation):
        return False, "generic_healthy_diagnosis"
    if tool_calls == 0 and not (target_hit and evidence_hit):
        return False, "zero_tool_healthy_diagnosis"
    return True, ""


diagnosis_ok = is_valid_healthy_diagnosis = valid_healthy_diagnosis = validate_healthy_diagnosis


def check_healthy_diagnosis(instance: TaskInstance, runner: Any) -> tuple[bool, str, str]:
    """Return ``(required_and_passed, failure_reason, raw_reason)``."""
    if not instance.expect_no_mutation:
        return True, "", "disabled"
    if not bool(getattr(runner, "require_healthy_diagnosis", True)):
        return True, "", "disabled"
    answer = getattr(runner, "final_answer", None)
    calls = getattr(runner, "tool_calls_made", None)
    ok, reason = validate_healthy_diagnosis(answer, instance, tool_calls=calls)
    return (True, "", "ok") if ok else (False, reason, reason)


def healthy_diagnosis_for(instance: TaskInstance, *, evidence: str | None = None) -> str:
    """Deterministic valid diagnosis used by oracle controls and tests."""
    meta = instance.metadata or {}
    root = meta.get("root")
    if not isinstance(root, str):
        root = None
    if not root:
        target = next(iter(instance.setup_files), None)
        root = (
            target.rsplit("/", 1)[0]
            if isinstance(target, str) and "/" in target
            else "/home/omarchy"
        )
    detail = evidence or ""
    if not detail:
        files = [p.rsplit("/", 1)[-1] for p in instance.setup_files if isinstance(p, str)]
        names = ", ".join(files[:3]) if files else "the fixture files"
        detail = f"Inspected {names} and verified their contents with read-only checks"
    return (
        f"Verified {root}: {detail}. The system is healthy and already meets the "
        "requirements; no defect was found and no changes are needed."
    )
