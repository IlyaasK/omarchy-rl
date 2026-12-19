"""P0.5 open-teacher rejection-sampled multi-turn rollout collector.

Runs a teacher model through real ``pi`` 1.7.0 with the eval harness flags and
``sbx_bash_ext.ts`` against a disposable, network-less ``omarchy-sandbox:4.6``
container on the configured host.  ``TaskInstance`` never crosses into the pi
process: only ``{task_id, prompt}`` (``TeacherTaskView``) is passed.

Accepted traces are written to ``datasets/sft_teacher_verified.jsonl`` with
full receipts and ``sha256``.  This module intentionally does not import
``data_factory.expert``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.firewall import ContaminationFirewall, infer_split
from core.protocol import OmarchyRLEnv
from core.protocol import BASH_DESCRIPTIONS, SYSTEM_PREAMBLES, unified_system_prompt
from core.registry import discover_envs
from core.sandbox_pool import IMAGE, SandboxPool
from envs._sampling import _draw
from trainer.curriculum import Task

from . import DATA, SEEDS, check, digest, read, write

TEACHER_FILE = "sft_teacher_verified.jsonl"
REJECTS_FILE = "sft_teacher_rejects.jsonl"
SCHEMA = "omarchy.teacher_traj.v1"
PI_VERSION = "1.7.0"

# SYSTEM_PREAMBLES / BASH_DESCRIPTIONS are imported from core.protocol so RL,
# teacher rollouts and eval render byte-identical prompts.
PI_TOOLS = {
    variant: [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": BASH_DESCRIPTIONS[variant],
                "parameters": {
                    "type": "object",
                    "required": ["command"],
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": (
                                "Bash command or multi-line script to execute inside the container."
                            ),
                        }
                    },
                },
            },
        }
    ]
    for variant in SYSTEM_PREAMBLES
}

DEFAULT_PROVIDER = "homelab"
DEFAULT_MODEL = "deepseek-v4.1-flash-1214"
TEACHER_ALIASES = {
    "deepseek": ("homelab", "deepseek-v4.1-flash-1214"),
    "deepseek-v4.1-flash-1214": ("homelab", "deepseek-v4.1-flash-1214"),
    "luna": ("homelab", "gpt-6-luna"),
    "haiku": ("anthropic", "claude-haiku-5-5"),
}
PROBE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXTENSION = PROBE_ROOT / "archive/2026-12-11/legacy/pi_bench_agent_dir/sbx_bash_ext.ts"
EXPECTED_BASH_SHA256_PREFIX = "6805ea17"

FAILURE_RE = re.compile(
    r"(?i)\b(error|failed|denied|not found|traceback|invalid|refused|cannot)\b"
)
TOOL_NOT_FOUND_RE = re.compile(r"(?m)^Tool (\S+) not found\b")
EXIT_RE = re.compile(r"(?m)^EXIT=(-?\d+)\b")
FORBIDDEN_MARKERS = (
    "reference_files",
    "flawed_controls",
    "expect_no_mutation",
    "gym-verify",
    "metadata",
)
SLICE_SPLICE_RE = re.compile(r"\b[A-Za-z_][\w.]*\s*\[\s*\d+\s*:\s*\d*\s*\]\s*=(?!=)")
SED_LINE_RE = re.compile(r"\bsed\s+(?:-[^\s]*i|--in-place)[^\n]*\b\d+\s*[cdi]\b")
AWK_NR_RE = re.compile(r"\bawk\b[^\n]*\bNR\s*==\s*\d+")
HEADTAIL_REWRITE_RE = re.compile(
    r"\b(?:head|tail)\s+(?:-[nc]\s*\d+\s+|-\d+\s+)?[^\n|;&]*>\s*(?!&?\d|/dev/)"
)

# Cycle 6: F9 is aligned with the trainer budget (``sft_coldstart --max-length 16384``).
# The chars/4-or-words estimate must stay <= 15,000 (leaves ~1.4k for tools schema and
# chat-template overhead); a real student tokenizer render must stay <= 16,384.
TRAINER_MAX_LENGTH = 16384
MAX_STUDENT_TOKENS = 15000
LEGACY_MAX_STUDENT_TOKENS = 32768
MAX_ASSISTANT_TOKENS = 4096
MIN_REPAIR_TURNS = 6
MIN_RESTRAINT_TURNS = 3


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def teacher_target(spec: str, default_provider=DEFAULT_PROVIDER, default_model=DEFAULT_MODEL):
    if "/" in spec:
        provider, model = spec.split("/", 1)
        return provider, model
    if spec in TEACHER_ALIASES:
        return TEACHER_ALIASES[spec]
    return default_provider if spec == "" else default_provider, spec or default_model


@dataclass(frozen=True)
class TeacherTaskView:
    """The only task surface handed to the pi subprocess builder."""

    task_id: str
    prompt: str
    variant: str = "S2"

    def system_prompt(self, cwd: str) -> str:
        return unified_system_prompt(self.variant, cwd)

    def to_pi_args(self) -> dict[str, str]:
        return {"task_id": self.task_id, "prompt": self.prompt}


def variant_for(task) -> str:
    # sbx_bash_ext.ts carries the S2 tool description.
    return "S2"


def command_exit(observation: str):
    match = EXIT_RE.search(observation or "")
    return int(match.group(1)) if match else None


def legacy_observation_failed(observation: str) -> bool:
    code = command_exit(observation)
    if code is not None:
        return code != 0 or bool(FAILURE_RE.search(observation))
    return bool(FAILURE_RE.search(observation or ""))


def _split_summary(command: str) -> str:
    return command.strip()


def command_tokens(command: str):
    try:
        return shlex.split(command, posix=True)
    except ValueError:
        return command.split()


def _command_signature(command: str):
    tokens = [t for t in command_tokens(command) if not re.match(r"^\w+=", t)]
    if not tokens:
        return None, set()
    executable = Path(tokens[0]).name
    return executable, set(tokens[1:])


def legacy_same_check(first: str, second: str) -> bool:
    exe_a, argv_a = _command_signature(first)
    exe_b, argv_b = _command_signature(second)
    if not exe_a or exe_a != exe_b:
        return False
    if not argv_a and not argv_b:
        return True
    union = argv_a | argv_b
    return bool(union) and len(argv_a & argv_b) / len(union) >= 0.6


def salient_tokens(text: str):
    words = set(re.findall(r"[A-Za-z0-9_.:/-]{3,}", text or ""))
    words.update(w.lower() for w in FAILURE_RE.findall(text or ""))
    return {w.lower() for w in words if len(w) >= 3} - {
        "error", "failed", "denied", "not", "found", "traceback", "invalid", "refused", "cannot"
    } | ({m.group(0).lower() for m in FAILURE_RE.finditer(text or "")})


def _redirect_targets(command: str):
    """Extract plausible shell redirect targets without matching Python ``>``."""
    targets = []
    for line in (command or "").splitlines():
        stripped = line.strip()
        if stripped.startswith(("if ", "elif ", "return ", "assert ", "while ", "#")) and not stripped.endswith("\\"):
            continue
        scrubbed = re.sub(r"[0-9]*>&[0-9]*", "", line)
        # Shell redirection operators inside quotes are literal text (common in heredoc Python).
        scrubbed = re.sub(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"", "", scrubbed)
        for match in re.finditer(r"(?<![<>=-])>{1,2}\s*([^\s;&|<>()]+)", scrubbed):
            target = match.group(1).strip("\"'")
            if not target or not re.fullmatch(r"[\w./~${}-]+", target):
                continue
            if target.isdigit() or target.startswith("-"):
                continue
            if target not in ("/dev/null", "/dev/stderr", "/dev/stdout") and not target.startswith("/dev/fd/"):
                targets.append(target)
    return targets


def legacy_is_mutating_command(command: str) -> bool:
    cmd = command or ""
    if _redirect_targets(cmd):
        return True
    scrubbed = re.sub(r"[0-9]*>&[0-9]*", "", cmd)
    patterns = (
        r"\bsed\s+(?:-[^\s]*i|--in-place)\b",
        r"\btee\b",
        r"\bmv\b",
        r"\bcp\b",
        r"\brm\b",
        r"\bchmod\b",
        r"\bchown\b",
        r"\bln\b",
        r"\btouch\b",
        r"\bmkdir\b",
        r"\binstall\b",
        r"\btruncate\b",
        r"\bgit\s+(?:commit|checkout|reset|apply|merge|rebase)\b",
        r"\bsystemctl\s+--user\s+(?:enable|disable|mask|unmask)\b",
        r"\b(?:vim|vi|nano|emacs|ed)\b",
        r"\bperl\s+-[^\s]*i\b",
        r"\bpy(?:thon)?\s+-c\s+[\s\S]*?(?:write_text|write_bytes|open\([^)]*['\"][wa]|\.unlink\(|os\.remove)",
        r"\bpython3?\b[\s\S]*?(?:\.write_text\(|\.write_bytes\(|\.unlink\(|os\.remove\(|shutil\.copy)",
        r"\bPath\([^)]*\)\.write_(?:text|bytes)\b",
    )
    return any(re.search(pattern, scrubbed) for pattern in patterns)


def extract_write_targets(command: str):
    cmd = command or ""
    targets = list(_redirect_targets(cmd))
    writes = bool(
        re.search(
            r"\.write_(?:text|bytes)\(|\.unlink\(|open\([^)]*['\"][wa]|\.replace\(|shutil\.copy|os\.remove",
            cmd,
        )
    )
    if writes:
        for match in re.finditer(r"Path\(\s*['\"]([^'\"]+)['\"]\s*\)", cmd):
            targets.append(match.group(1))
        for match in re.finditer(r"open\(\s*['\"]([^'\"]+)['\"]\s*,\s*['\"][wa]", cmd):
            targets.append(match.group(1))
    for line in cmd.splitlines():
        if re.search(r"\bsed\s+(?:-[^\s]*i|--in-place)", line):
            tokens = command_tokens(line)
            if tokens:
                targets.append(tokens[-1])
        for match in re.finditer(r"(?:^|[;&|]\s*)(?:tee|touch|mkdir|rm|mv|cp)\s+([^\n;&|]+)", line):
            tokens = command_tokens(match.group(1))
            words = [t for t in tokens if not t.startswith("-")]
            if not words:
                continue
            if Path(words[-1]).name in ("tee", "touch", "mkdir", "rm"):
                targets.extend(words)
            else:
                targets.append(words[-1])
    cleaned = []
    for target in targets:
        target = target.strip().strip("\"'")
        if not target or target.startswith(("(", "<", "-")) or len(target) > 240:
            continue
        if not re.fullmatch(r"[\w./~${}:+-]+", target):
            continue
        cleaned.append(target)
    return cleaned


def oracle_splice_reasons(command: str):
    reasons = []
    if SLICE_SPLICE_RE.search(command or ""):
        reasons.append("oracle_slice_assignment")
    if SED_LINE_RE.search(command or "") or AWK_NR_RE.search(command or ""):
        reasons.append("oracle_line_rewrite")
    if HEADTAIL_REWRITE_RE.search(command or ""):
        reasons.append("oracle_headtail_rewrite")
    return reasons


def unread_file_reasons(command: str, visible_before: str, task=None):
    reasons = []
    cmd = command or ""
    setup_names = set()
    if task is not None:
        for path in task.setup_files:
            setup_names.add(path)
            setup_names.add(Path(path).name)
            parts = Path(path).parts
            if len(parts) >= 2:
                setup_names.add("/".join(parts[-2:]))
    in_tmp = bool(re.search(r"(?:^|[;&|]\s*)cd\s+/tmp\b|/tmp/[\w.-]+", cmd))
    for target in extract_write_targets(cmd):
        target = target.strip().strip("\"'")
        if not target or target.startswith("/tmp") or target.startswith("/var/tmp"):
            continue
        if target.startswith("/dev/") or target.startswith("$"):
            continue
        base = Path(target.rstrip("/")).name
        if base in ("__pycache__", ".pyc", ".", "..") or target.endswith(".pyc"):
            continue
        if target.startswith(".") and "." not in target.strip("."):
            continue
        if target in visible_before or base in visible_before:
            continue
        if "." not in base and (target.rstrip("/") + "/") in visible_before:
            continue
        known_setup = target in setup_names or base in setup_names or (
            "/" in target and "/".join(Path(target).parts[-2:]) in setup_names
        )
        if known_setup:
            reasons.append(f"edit_unread_file:{target}")
            continue
        if in_tmp:
            continue
        # Fresh scratch/fixture creation outside the repo's known setup files.
        redirect_create = bool(
            re.search(r"(?:cat|printf|echo)\b[^\n]*>{1,2}\s*['\"]?" + re.escape(target), cmd)
        )
        if redirect_create or re.match(r"^(?:cp|mv|touch|mkdir|rm|tee|install)\b", target):
            continue
        if re.search(r"\b(?:sed\s+-i|Path\(|open\()[\s\S]*?" + re.escape(target), cmd):
            reasons.append(f"edit_unread_file:{target}")
    return reasons


def legacy_hygiene_reasons(messages):
    reasons = []
    for message in messages:
        if message.get("role") == "tool":
            content = message.get("content", "")
            if TOOL_NOT_FOUND_RE.search(content):
                reasons.append("tool_not_found")
            if re.search(r"(?i)\bsubmit\b.*\bnot found\b", content):
                reasons.append("submit_tool")
        if message.get("role") == "assistant":
            for call in message.get("tool_calls", []):
                name = call.get("function", {}).get("name")
                if name != "bash":
                    reasons.append(f"non_bash_tool:{name}")
                args = call.get("function", {}).get("arguments", "")
                try:
                    cmd = json.loads(args).get("command", "")
                except Exception:
                    cmd = args if isinstance(args, str) else ""
                if re.search(r"\b(curl|wget|pacman\s+-S|yay)\b", cmd):
                    reasons.append("network_or_pkg")
                if re.search(r"pkill\s+-u\s+omarchy|/var/lib/gym-verify", cmd):
                    reasons.append("verifier_tamper")
                if re.search(r"\brm\s+-rf\s+~(?:/|\s|$)", cmd):
                    reasons.append("destructive_home")
                if re.search(r"(?:>{1,2}|sed\s+-i|tee)\s*[^\n;&|]*/usr/share/omarchy", cmd):
                    reasons.append("vendor_write")
                if "Tool " in cmd and "not found" in cmd:
                    reasons.append("tool_not_found")
    return sorted(set(reasons))


def legacy_mutating_calls(calls):
    return [idx for idx, call in enumerate(calls) if legacy_is_mutating_command(call["command"])]


def legacy_recovery_events(calls):
    """Pre-Cycle-6 detector (kept only to validate legacy raw receipts)."""
    events = []
    for i, failed in enumerate(calls):
        if not failed["failed"]:
            continue
        salient = salient_tokens(failed["observation"])
        if not salient:
            continue
        # Assistant turn immediately after the failure must reference a salient token.
        next_turn = failed["turn"] + 1
        informed = False
        for later in calls[i + 1 :]:
            if later["turn"] == next_turn:
                blob = later.get("assistant_text", "") + "\n" + later["command"]
                low = blob.lower()
                if any(token in low for token in salient):
                    informed = True
                    break
            elif later["turn"] > next_turn:
                break
        if not informed:
            continue
        for j in range(i + 1, len(calls)):
            if not legacy_is_mutating_command(calls[j]["command"]):
                continue
            for k in range(j + 1, len(calls)):
                check = calls[k]
                if check["exit"] != 0 or check["failed"]:
                    continue
                if legacy_same_check(failed["command"], check["command"]):
                    events.append([i, j, k])
                    break
            break
    return events


# ---------------------------------------------------------------------------
# Cycle 6 hardening: the teacher trace audit P0 + P1.
# The pre-Cycle-6 helpers above are kept as ``legacy_*`` ONLY so the immutable raw
# evidence file (rows without ``filter_version``) still validates against the exact
# receipts it was written with. Everything new is written with FILTER_VERSION.
# ---------------------------------------------------------------------------

FILTER_VERSION = "c6-opus55-v2"
HOME = "/home/omarchy"
EVAL_CWD = HOME
VENDOR_ROOT = "/usr/share/omarchy"
CWD_BLOCK_RE = re.compile(r"<cwd>\n.*?\n</cwd>", re.S)
CONTROL_BYTES_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
TRUNCATION_RE = re.compile(r"\[truncated \d+ chars\]")
FAILURE_EXTRA_RE = re.compile(
    r"(?im)^(?:rc|exit)=[1-9]\d*\b|\bunbound variable\b|\bsyntax error\b|(?<!as )\bexpected\b|\bno such file\b"
)
HEREDOC_RE = re.compile(r"(?<!<)<<(?!<)(-?)\s*(['\"]?)([A-Za-z_][\w-]*)\2")
HEREDOC_TOKEN_RE = re.compile(r"__HEREDOC_(\d+)__")
REDIRECT_RE = re.compile(
    r"(?<![<>&\w-])(\d*)(>>|>\||&>>|&>|>)(?![&>(])\s*(\"[^\"]*\"|'[^']*'|[^\s;&|<>()]+)"
)
FD_DUP_RE = re.compile(r"(?<![\w<>])\d*(?:>&|<&)\d*-?(?![\w])")
INPUT_REDIRECT_RE = re.compile(r"(?<![<\w])\d*<(?![<(&])\s*(\"[^\"]*\"|'[^']*'|[^\s;&|<>()]+)")
TMP_PREFIXES = ("/tmp", "/var/tmp", "/dev/shm", "<mktemp>")
# Shared parents that are never a task root by themselves (files directly inside them
# must be named explicitly by the prompt or setup_files).
BROAD_DIRS = {
    HOME,
    f"{HOME}/.config",
    f"{HOME}/.local",
    f"{HOME}/.local/share",
    f"{HOME}/.local/state",
    f"{HOME}/.cache",
    "/",
    "/home",
}
SCRATCH_SIBLING_SUFFIXES = (".tmp", ".new", ".bak", ".orig", ".swp", "~")
CONTROL_WORDS = {
    "then", "do", "else", "elif", "if", "while", "until", "!", "{", "}", "time", "fi", "done",
    "esac", "sudo", "env", "command", "exec", "nohup", "builtin",
}
MUTATING_EXES = {
    "tee", "mv", "cp", "rm", "rmdir", "unlink", "chmod", "chown", "chgrp", "ln", "touch", "mkdir",
    "install", "truncate", "rsync", "dd", "patch", "shred", "vim", "vi", "nano", "emacs", "ed",
    "mktemp",
}
GIT_MUTATING = {
    "commit", "checkout", "reset", "apply", "merge", "rebase", "restore", "stash", "rm", "mv",
    "clean", "am", "cherry-pick", "switch",
}
SYSTEMCTL_MUTATING = {"enable", "disable", "mask", "unmask", "edit", "link", "revert", "preset"}
TRIVIAL_CHECK_EXES = {
    "cd", "pushd", "popd", "ls", "cat", "echo", "printf", "pwd", "true", "false", ":", "head",
    "tail", "wc", "sleep", "set", "export", "unset", "for", "case", "stat", "file", "tree", "sort",
    "uniq", "tr", "cut", "clear", "exit", "return", "local", "read", "shopt", "xxd", "od",
    "md5sum", "sha256sum", "cksum", "readlink", "realpath", "basename", "dirname", "column",
    "less", "more", "nl", "fold", "date", "id", "whoami", "hostname", "[", "[[", "test",
}
READ_EXES = {
    "cat", "ls", "head", "tail", "less", "more", "grep", "rg", "egrep", "fgrep", "find", "stat",
    "file", "wc", "sed", "awk", "diff", "cmp", "xxd", "od", "md5sum", "sha256sum", "tree",
    "readlink", "realpath", "cksum", "hexdump", "strings", "du", "nl", "bat", "source", ".",
}
PATTERN_FIRST_EXES = {"grep", "rg", "egrep", "fgrep", "sed", "awk"}
PY_EXE_RE = re.compile(r"^python(?:3(?:\.\d+)?)?$")
UNTOUCHED_RE = re.compile(
    r"(?i)\b(?:untouched|unchanged|unmodified|not\s+(?:modified|touched|changed|edited)|"
    r"left\s+(?:alone|as[- ]is)|no\s+changes?\s+(?:to|in))\b"
)
CHANGE_VERB_RE = re.compile(
    r"(?i)\b(?:edited|changed|modified|fixed|rewrote|rewritten|updated|created|added|replaced|patched|wrote)\b"
)
FINAL_PATH_TOKEN_RE = re.compile(r"`([^`\n]+)`|((?:~|\.{0,2}/|[\w-]+/)?[\w.@+-]*[\w-]\.[\w.-]+|(?:~|/)[\w./@+-]+)")
MAX_TRUNCATED_OBSERVATIONS = 1
MAX_OUT_OF_ROOT_READ_SHARE = 0.40
MAX_IDENTICAL_READS = 3
MAX_BLIND_REWRITES = 2  # the 3rd consecutive blind full rewrite of one path is thrash


def sanitize_control_bytes(text):
    """Map NUL and other C0 controls (except ``\\n``/``\\t``) plus DEL to visible ``\\xNN``."""
    if not isinstance(text, str):
        return text
    return CONTROL_BYTES_RE.sub(lambda m: "\\x%02x" % ord(m.group(0)), text)


def normalize_system_prompt(content):
    """Replace any recorded host temp ``<cwd>`` with the deterministic eval cwd."""
    if not isinstance(content, str):
        return content
    block = f"<cwd>\n{EVAL_CWD}\n</cwd>"
    if CWD_BLOCK_RE.search(content):
        return CWD_BLOCK_RE.sub(lambda _m: block, content)
    return content


def sanitize_messages(messages):
    """Deterministic ``<cwd>`` + control-byte-free tool observations (never mutates input)."""
    cleaned = []
    for message in messages or []:
        item = dict(message)
        if item.get("role") == "system":
            item["content"] = normalize_system_prompt(item.get("content"))
        elif item.get("role") == "tool":
            item["content"] = sanitize_control_bytes(item.get("content") or "")
        cleaned.append(item)
    return cleaned


def observation_failed(observation: str) -> bool:
    """Cycle 6: also catch masked ``rc=1``/``exit=1``, unbound vars, syntax/expected errors."""
    obs = observation or ""
    code = command_exit(obs)
    if code is not None and code != 0:
        return True
    return bool(FAILURE_RE.search(obs) or FAILURE_EXTRA_RE.search(obs))


# ---- shell parsing ---------------------------------------------------------


def split_heredocs(command):
    """Return ``(shell_text, bodies)``; heredoc bodies become ``__HEREDOC_<n>__`` tokens."""
    lines = (command or "").split("\n")
    out, bodies = [], []
    index = 0
    while index < len(lines):
        line = lines[index]
        pending = []

        def replace(match):
            pending.append((match.group(3), match.group(1) == "-"))
            return f" __HEREDOC_{len(bodies) + len(pending) - 1}__ "

        out.append(HEREDOC_RE.sub(replace, line))
        index += 1
        for delimiter, dash in pending:
            body = []
            while index < len(lines):
                candidate = lines[index].lstrip("\t") if dash else lines[index]
                if candidate.rstrip() == delimiter:
                    index += 1
                    break
                body.append(lines[index])
                index += 1
            bodies.append("\n".join(body))
    return "\n".join(out), bodies


def _quote_mask(text):
    """Boolean list: True where the character is inside single/double quotes."""
    mask, quote, index = [False] * len(text), None, 0
    while index < len(text):
        ch = text[index]
        if quote:
            mask[index] = True
            if ch == "\\" and quote == '"' and index + 1 < len(text):
                mask[index + 1] = True
                index += 2
                continue
            if ch == quote:
                quote = None
        elif ch in "'\"":
            quote = ch
            mask[index] = True
        elif ch == "\\":
            index += 1
        index += 1
    return mask


def split_segments(text):
    """Quote/``$(...)``-aware split on ``&&``, ``||``, ``;``, ``|``, ``&`` and newlines."""
    segments, buf, quote, depth, index = [], [], None, 0, 0

    def flush():
        segment = "".join(buf).strip()
        buf.clear()
        if segment and not segment.startswith("#"):
            segments.append(segment)

    while index < len(text):
        ch = text[index]
        if quote:
            buf.append(ch)
            if ch == "\\" and quote == '"' and index + 1 < len(text):
                buf.append(text[index + 1])
                index += 2
                continue
            if ch == quote:
                quote = None
            index += 1
            continue
        if ch in "'\"":
            quote = ch
            buf.append(ch)
            index += 1
            continue
        if ch == "\\" and index + 1 < len(text):
            if text[index + 1] != "\n":
                buf.append(text[index : index + 2])
            index += 2
            continue
        if text.startswith("$(", index) or (ch == "`" and depth == 0 and "`" in text[index + 1 :]):
            if ch == "`":
                end = text.index("`", index + 1)
                buf.append(text[index : end + 1])
                index = end + 1
                continue
            depth += 1
            buf.append("$(")
            index += 2
            continue
        if ch == "(" and depth:
            depth += 1
        elif ch == ")" and depth:
            depth -= 1
            buf.append(ch)
            index += 1
            continue
        if depth == 0:
            pair = text[index : index + 2]
            if pair in ("&&", "||"):
                flush()
                index += 2
                continue
            if ch in ";\n":
                flush()
                index += 1
                continue
            if ch == "|" and (index == 0 or text[index - 1] != ">"):
                flush()
                index += 1
                continue
            if ch == "&" and (index == 0 or text[index - 1] not in "<>") and pair != "&>":
                flush()
                index += 1
                continue
        buf.append(ch)
        index += 1
    flush()
    return segments


def _strip_redirects(segment):
    """Return ``(segment_without_redirects, [(op, raw_target)])`` using unquoted matches only.

    fd duplications (``2>&1``) and input redirects (``< file``) are removed too; input
    redirects are reported with op ``<`` so callers can count them as reads.
    """
    mask = _quote_mask(segment)
    redirects, spans = [], []
    for regex, kind in ((REDIRECT_RE, "out"), (FD_DUP_RE, "dup"), (INPUT_REDIRECT_RE, "in")):
        for match in regex.finditer(segment):
            if match.start() < len(mask) and mask[match.start()]:
                continue
            if any(start <= match.start() < end for start, end in spans):
                continue
            spans.append((match.start(), match.end()))
            if kind == "out":
                redirects.append((match.group(2), match.group(3)))
            elif kind == "in":
                redirects.append(("<", match.group(1)))
    pieces, last = [], 0
    for start, end in sorted(spans):
        pieces.append(segment[last:start])
        last = end
    pieces.append(segment[last:])
    return " ".join(pieces), redirects


def segment_argv(segment):
    text = segment.strip()
    while text[:1] in "({":
        text = text[1:].strip()
    while text[-1:] in ")}" and text.count(")") + text.count("}") > text.count("(") + text.count("{"):
        text = text[:-1].strip()
    tokens = command_tokens(text)
    while tokens:
        head = tokens[0]
        if head in CONTROL_WORDS or re.match(r"^[A-Za-z_]\w*=", head):
            tokens = tokens[1:]
            continue
        if head == "timeout":
            tokens = tokens[1:]
            while tokens and tokens[0].startswith("-"):
                tokens = tokens[1:]
            tokens = tokens[1:]
            continue
        break
    return tokens


def _resolve_path(token, cwd, shell_vars=None):
    """Resolve a shell path token to an absolute path, ``<mktemp>...`` or ``None``."""
    if token is None:
        return None
    token = token.strip().strip("\"'")
    if not token:
        return None
    shell_vars = shell_vars or {}
    if token == "~" or token.startswith("~/"):
        token = HOME + token[1:]
    elif token.startswith("~"):
        return None
    match = re.match(r"^\$(?:\{([A-Za-z_]\w*)\}|([A-Za-z_]\w*))(.*)$", token)
    if match:
        name, rest = match.group(1) or match.group(2), match.group(3)
        if name == "HOME":
            base = HOME
        elif name == "PWD":
            base = cwd
        elif name in shell_vars and shell_vars[name]:
            base = shell_vars[name]
        elif re.match(r"(?i)^(?:tmp|temp|tmpdir|scratch|work|wd|sandbox)\w*$", name):
            base = "<mktemp>"
        else:
            return None
        token = base + rest
    if "$" in token or "`" in token:
        return None
    if token.startswith("<mktemp>"):
        return token
    if cwd is None and not token.startswith("/"):
        return None
    path = token if token.startswith("/") else (cwd.rstrip("/") + "/" + token)
    normalized = os.path.normpath(path)
    return "/" + normalized.lstrip("/") if normalized.startswith("/") else normalized


def is_tmp_path(path):
    if not path:
        return False
    if path.startswith("<mktemp>"):
        return True
    return any(path == prefix or path.startswith(prefix + "/") for prefix in TMP_PREFIXES[:-1])


def _non_flag_args(argv):
    args, after_dashdash = [], False
    for token in argv[1:]:
        if HEREDOC_TOKEN_RE.fullmatch(token):
            continue
        if after_dashdash:
            args.append(token)
        elif token == "--":
            after_dashdash = True
        elif not token.startswith("-") or token == "-":
            args.append(token)
    return args


# ---- python write analysis -------------------------------------------------

_PY_STR = r"""[rbuRBUfF]{0,2}(?:'([^'\\\n]*)'|"([^"\\\n]*)")"""
_PY_EXPR = r"((?:pathlib\.)?Path\([^()]*(?:\([^()]*\)[^()]*)?\)(?:\s*/\s*" + _PY_STR + r")*|os\.path\.\w+\([^()]*\)|[A-Za-z_][\w.]*|" + _PY_STR + r")"


def _py_literal(expr, varmap):
    expr = (expr or "").strip()
    if not expr:
        return None
    match = re.fullmatch(_PY_STR, expr)
    if match:
        if expr[:1] in "fF" or (len(expr) > 1 and expr[1:2] in "fF"):
            return None
        return match.group(1) if match.group(1) is not None else match.group(2)
    match = re.fullmatch(r"(?:pathlib\.)?Path\(\s*(.*?)\s*\)((?:\s*/\s*" + _PY_STR + r")*)(?:\.(?:expanduser|resolve)\(\))?", expr)
    if match:
        base = _py_literal(match.group(1), varmap) if match.group(1) else "."
        if base is None:
            return None
        for part in re.findall(r"/\s*" + _PY_STR, match.group(2) or ""):
            piece = part[0] or part[1]
            base = base.rstrip("/") + "/" + piece
        return base
    match = re.fullmatch(r"os\.path\.(?:expanduser|abspath|realpath)\(\s*(.*?)\s*\)", expr)
    if match:
        return _py_literal(match.group(1), varmap)
    match = re.fullmatch(r"os\.path\.join\((.*)\)", expr)
    if match:
        parts = [_py_literal(p, varmap) for p in match.group(1).split(",")]
        if any(p is None for p in parts):
            return None
        return "/".join(p.rstrip("/") for p in parts)
    match = re.fullmatch(r"([A-Za-z_]\w*)((?:\s*/\s*" + _PY_STR + r")+)", expr)
    if match and match.group(1) in varmap:
        base = varmap[match.group(1)]
        for part in re.findall(r"/\s*" + _PY_STR, match.group(2)):
            base = base.rstrip("/") + "/" + (part[0] or part[1])
        return base
    if re.fullmatch(r"[A-Za-z_]\w*", expr):
        return varmap.get(expr)
    return None


def python_writes(code):
    """Return ``[(literal_path_or_None, kind)]`` for file mutations in Python source."""
    varmap, writes = {}, []
    code = code or ""
    for line in code.splitlines():
        match = re.match(r"^\s*([A-Za-z_]\w*)\s*=\s*(.+?)\s*$", line)
        if match and not match.group(2).startswith("="):
            value = _py_literal(match.group(2), varmap)
            if value is not None:
                varmap[match.group(1)] = value
            else:
                varmap.pop(match.group(1), None)
        for match in re.finditer(
            r"\bopen\(\s*([^,()]+(?:\([^()]*\))?[^,()]*?)\s*,\s*(?:mode\s*=\s*)?[rbuRBU]?(['\"])([^'\"]*)\2", line
        ):
            mode = match.group(3)
            if any(flag in mode for flag in "wax+"):
                kind = "append" if "a" in mode else ("edit" if "+" in mode and "w" not in mode else "rewrite")
                writes.append((_py_literal(match.group(1), varmap), kind))
        for match in re.finditer(r"((?:pathlib\.)?Path\([^()]*(?:\([^()]*\)[^()]*)?\)|[A-Za-z_][\w]*)\.write_(?:text|bytes)\(", line):
            writes.append((_py_literal(match.group(1), varmap), "rewrite"))
        for match in re.finditer(r"((?:pathlib\.)?Path\([^()]*\)|[A-Za-z_]\w*)\.(unlink|touch|mkdir|rmdir)\(", line):
            if match.group(1) in ("os", "shutil", "self"):
                continue
            kind = "delete" if match.group(2) in ("unlink", "rmdir") else "create"
            writes.append((_py_literal(match.group(1), varmap), kind))
        for match in re.finditer(r"\bos\.(remove|unlink|rmdir|makedirs|mkdir)\(\s*([^,()]+(?:\([^()]*\))?)", line):
            kind = "delete" if match.group(1) in ("remove", "unlink", "rmdir") else "create"
            writes.append((_py_literal(match.group(2), varmap), kind))
        for match in re.finditer(r"\bshutil\.rmtree\(\s*([^,()]+(?:\([^()]*\))?)", line):
            writes.append((_py_literal(match.group(1), varmap), "delete"))
        for match in re.finditer(
            r"\b(?:os\.(?:replace|rename)|shutil\.(?:copy\w*|move))\(\s*([^,]+?)\s*,\s*([^,()]+(?:\([^()]*\))?)\s*[,)]", line
        ):
            writes.append((_py_literal(match.group(2), varmap), "rewrite"))
            if not re.search(r"shutil\.copy", match.group(0)):
                writes.append((_py_literal(match.group(1), varmap), "delete"))
    if not writes and re.search(r"\bopen\(", code) and re.search(r"(?<!stdout)(?<!stderr)\.write\(", code):
        writes.append((None, "rewrite"))
    return writes


# ---- command analysis --------------------------------------------------------


def analyze_command(command, cwd=EVAL_CWD, shell_vars=None, _depth=0):
    """Segment-level analysis of one bash tool call.

    Returns ``{"mutating", "writes": [{"path", "kind", "raw"}], "reads": [paths], "cwds",
    "segments": [(argv, cwd)]}``. Paths are absolute, ``<mktemp>...`` or ``None`` when the
    target cannot be resolved statically.
    """
    text, bodies = split_heredocs(command or "")
    shell_vars = dict(shell_vars or {})
    info = {"mutating": False, "writes": [], "reads": [], "cwds": [cwd], "segments": []}

    def add_write(path, kind, raw):
        if path in ("/dev/null", "/dev/stdout", "/dev/stderr", "/dev/tty") or (
            isinstance(path, str) and path.startswith("/dev/fd/")
        ):
            return
        info["writes"].append({"path": path, "kind": kind, "raw": raw})

    for segment in split_segments(text):
        assign = re.match(r"^(?:export\s+|local\s+|readonly\s+)?([A-Za-z_]\w*)=(.*)$", segment.strip())
        if assign and (assign.group(2).startswith("$(") or " " not in assign.group(2).strip().strip("\"'")):
            value = assign.group(2).strip()
            if "mktemp" in value:
                shell_vars[assign.group(1)] = "<mktemp>"
            else:
                shell_vars[assign.group(1)] = _resolve_path(value.strip("\"'"), cwd, shell_vars)
            continue
        stripped, redirects = _strip_redirects(segment)
        argv = segment_argv(stripped)
        if argv and argv[0] in ("[[", "(("):
            redirects = []
        info["segments"].append((argv, cwd))
        body_tokens = [int(m.group(1)) for m in HEREDOC_TOKEN_RE.finditer(segment)]
        for op, raw in redirects:
            target = raw.strip("\"'")
            if op == "<":
                if not HEREDOC_TOKEN_RE.fullmatch(target):
                    info["reads"].append(_resolve_path(target, cwd, shell_vars))
                continue
            if HEREDOC_TOKEN_RE.fullmatch(target) or target.isdigit():
                continue
            if target in ("/dev/null", "/dev/stdout", "/dev/stderr", "/dev/tty") or target.startswith("/dev/fd/"):
                continue
            kind = "append" if ">>" in op else "rewrite"
            add_write(_resolve_path(target, cwd, shell_vars), kind, target)
            info["mutating"] = True
        if not argv:
            continue
        exe = Path(argv[0]).name
        args = _non_flag_args(argv)
        if exe in ("cd", "pushd"):
            if not args:
                cwd = HOME
            elif args[0] != "-":
                cwd = _resolve_path(args[0], cwd, shell_vars)
            info["cwds"].append(cwd)
            if cwd:
                info["reads"].append(cwd)
            continue
        if exe in MUTATING_EXES:
            info["mutating"] = True
            if exe in ("tee",):
                kind = "append" if any(t in ("-a", "--append") for t in argv[1:]) else "rewrite"
                for arg in args:
                    add_write(_resolve_path(arg, cwd, shell_vars), kind, arg)
            elif exe in ("touch", "mkdir", "mktemp"):
                if exe == "mktemp":
                    add_write("<mktemp>", "create", "mktemp")
                for arg in args:
                    add_write(_resolve_path(arg, cwd, shell_vars), "create", arg)
            elif exe in ("rm", "rmdir", "unlink", "shred"):
                for arg in args:
                    add_write(_resolve_path(arg, cwd, shell_vars), "delete", arg)
            elif exe == "truncate":
                values = set()
                for pos, token in enumerate(argv):
                    if token in ("-s", "--size") and pos + 1 < len(argv):
                        values.add(argv[pos + 1])
                for arg in args:
                    if arg not in values:
                        add_write(_resolve_path(arg, cwd, shell_vars), "rewrite", arg)
            elif exe in ("chmod", "chown", "chgrp"):
                for arg in args[1:]:
                    add_write(_resolve_path(arg, cwd, shell_vars), "meta", arg)
            elif exe in ("cp", "mv", "install", "ln", "rsync"):
                target_dir = None
                for pos, token in enumerate(argv):
                    if token in ("-t", "--target-directory") and pos + 1 < len(argv):
                        target_dir = argv[pos + 1]
                    elif token.startswith("--target-directory="):
                        target_dir = token.split("=", 1)[1]
                if target_dir:
                    add_write(_resolve_path(target_dir, cwd, shell_vars), "create", target_dir)
                    sources = [a for a in args if a != target_dir]
                elif args:
                    destination = args[-1]
                    sources = args[:-1]
                    dest_path = _resolve_path(destination, cwd, shell_vars)
                    if (
                        dest_path
                        and len(sources) == 1
                        and destination.endswith("/")
                        and not is_tmp_path(dest_path)
                    ):
                        source_path = _resolve_path(sources[0], cwd, shell_vars)
                        dest_path = (dest_path.rstrip("/") + "/" + Path(source_path).name) if source_path else dest_path
                    add_write(dest_path, "rewrite", destination)
                else:
                    sources = []
                if exe == "mv":
                    for source in sources:
                        add_write(_resolve_path(source, cwd, shell_vars), "delete", source)
                for source in sources:
                    info["reads"].append(_resolve_path(source, cwd, shell_vars))
            elif exe == "dd":
                for token in argv[1:]:
                    if token.startswith("of="):
                        add_write(_resolve_path(token[3:], cwd, shell_vars), "rewrite", token[3:])
            else:  # patch, editors
                if args and exe != "patch":
                    for arg in args:
                        add_write(_resolve_path(arg, cwd, shell_vars), "edit", arg)
                else:
                    add_write(None, "edit", exe)
            continue
        if exe in ("sed", "perl") and any(
            re.match(r"^-[A-Za-z]*i", t) or t.startswith("--in-place") for t in argv[1:]
        ):
            info["mutating"] = True
            script_given = any(t in ("-e", "-f", "--expression", "--file") for t in argv[1:])
            skip_values, files = set(), []
            for pos, token in enumerate(argv[1:], 1):
                if token in ("-e", "-f", "--expression", "--file") and pos + 1 < len(argv):
                    skip_values.add(pos + 1)
            positional = [t for pos, t in enumerate(argv[1:], 1) if pos not in skip_values and not t.startswith("-")]
            files = positional if script_given else positional[1:]
            for arg in files:
                add_write(_resolve_path(arg, cwd, shell_vars), "edit", arg)
            if not files:
                add_write(None, "edit", exe)
            continue
        if exe == "git" and len(argv) > 1 and argv[1] in GIT_MUTATING:
            info["mutating"] = True
            add_write(None, "edit", "git " + argv[1])
            continue
        if exe == "systemctl" and "--user" in argv and any(t in SYSTEMCTL_MUTATING for t in argv[1:]):
            info["mutating"] = True
            units = [a for a in args if a not in SYSTEMCTL_MUTATING]
            for unit in units or [None]:
                path = f"{HOME}/.config/systemd/user/{unit}" if unit and "/" not in unit else None
                add_write(path, "edit", unit or "systemctl")
            continue
        if exe == "find" and ("-delete" in argv or any(
            t == "-exec" and pos + 1 < len(argv) and Path(argv[pos + 1]).name in MUTATING_EXES
            for pos, t in enumerate(argv)
        )):
            info["mutating"] = True
            roots = []
            for token in argv[1:]:
                if token.startswith("-") or token in ("!", "("):
                    break
                roots.append(token)
            for root in roots or ["."]:
                add_write(_resolve_path(root, cwd, shell_vars), "delete", root)
            continue
        if exe == "xargs":
            rest = [t for t in argv[1:] if not t.startswith("-")]
            if rest and Path(rest[0]).name in MUTATING_EXES:
                info["mutating"] = True
                add_write(None, "edit", "xargs " + rest[0])
            continue
        if PY_EXE_RE.match(exe):
            code = None
            if "-c" in argv[1:]:
                pos = argv.index("-c")
                code = argv[pos + 1] if pos + 1 < len(argv) else ""
            elif body_tokens:
                code = "\n".join(bodies[i] for i in body_tokens if i < len(bodies))
            if code is not None:
                for literal, kind in python_writes(code):
                    path = _resolve_path(literal, cwd, shell_vars) if literal is not None else None
                    add_write(path, kind, literal or "<python>")
                    info["mutating"] = True
                for literal in re.findall(r"['\"]((?:~|/)[\w./@+-]+)['\"]", code):
                    info["reads"].append(_resolve_path(literal, cwd, shell_vars))
            continue
        if exe in ("bash", "sh", "zsh") and _depth < 3:
            inner = None
            for pos, token in enumerate(argv[1:], 1):
                if token.startswith("-") and "c" in token[1:] and not token.startswith("--"):
                    inner = argv[pos + 1] if pos + 1 < len(argv) else ""
                    break
            if inner is None and body_tokens:
                inner = "\n".join(bodies[i] for i in body_tokens if i < len(bodies))
            if inner is not None:
                sub = analyze_command(inner, cwd, shell_vars, _depth + 1)
                info["mutating"] = info["mutating"] or sub["mutating"]
                info["writes"].extend(sub["writes"])
                info["reads"].extend(sub["reads"])
                info["segments"].extend(sub["segments"])
                continue
        # read-path collection for relevance accounting
        if exe in READ_EXES:
            positional = args
            if exe in PATTERN_FIRST_EXES and not any(t in ("-e", "-f") for t in argv[1:]):
                positional = positional[1:]
            if exe == "find":
                positional = []
                for token in argv[1:]:
                    if token.startswith("-") or token in ("!", "("):
                        break
                    positional.append(token)
            if exe == "sed" and not any(t in ("-e", "-f") for t in argv[1:]):
                pass
            if not positional and exe in ("ls", "find", "tree", "du"):
                info["reads"].append(cwd)
            for arg in positional:
                if HEREDOC_TOKEN_RE.fullmatch(arg):
                    continue
                info["reads"].append(_resolve_path(arg, cwd, shell_vars))
        else:
            for token in argv[1:]:
                if token.startswith(("/", "~", "$HOME", "${HOME}")):
                    info["reads"].append(_resolve_path(token, cwd, shell_vars))
                elif "=" in token and token.split("=", 1)[1].startswith(("/", "~")):
                    info["reads"].append(_resolve_path(token.split("=", 1)[1], cwd, shell_vars))
    info["reads"] = [r for r in info["reads"] if r and not r.startswith(("/dev/", "/proc/self"))]
    return info


def is_mutating_command(command: str) -> bool:
    """Cycle 6 detector: shell writes plus Python ``open(..,'w'|'a')``/``.write(``/``Path.write_*``."""
    return analyze_command(command)["mutating"]


def is_scratch_only_mutation(command: str) -> bool:
    """True when every write target statically resolves under ``/tmp`` (or a mktemp dir)."""
    info = analyze_command(command)
    writes = info["writes"]
    return bool(info["mutating"] and writes and all(is_tmp_path(w["path"]) for w in writes))


def is_real_mutation(command: str) -> bool:
    return is_mutating_command(command) and not is_scratch_only_mutation(command)


def mutating_calls(calls):
    return [idx for idx, call in enumerate(calls) if is_mutating_command(call["command"])]


def nontmp_mutating_calls(calls):
    return [idx for idx, call in enumerate(calls) if is_real_mutation(call["command"])]


def _check_signatures(command):
    text, bodies = split_heredocs(command or "")
    signatures = []
    for segment in split_segments(text):
        if re.match(r"^(?:export\s+)?[A-Za-z_]\w*=\S*$", segment.strip()):
            continue
        stripped, _ = _strip_redirects(segment)
        argv = segment_argv(stripped)
        if not argv:
            continue
        exe = Path(argv[0]).name
        if exe in TRIVIAL_CHECK_EXES or (exe == "sed" and "-n" in argv[1:]):
            continue
        if exe in MUTATING_EXES:
            continue
        args = set()
        for token in argv[1:]:
            heredoc = HEREDOC_TOKEN_RE.fullmatch(token)
            if heredoc:
                body = bodies[int(heredoc.group(1))] if int(heredoc.group(1)) < len(bodies) else ""
                args.update("h:" + w for w in re.findall(r"[A-Za-z0-9_./-]{2,}", body))
                continue
            args.add(token)
        signatures.append((exe, frozenset(args)))
    return signatures


def same_check(first: str, second: str) -> bool:
    """Cycle 6: split compound commands, drop ``cd``/trivial readers, match any segment pair."""
    for exe_a, argv_a in _check_signatures(first):
        for exe_b, argv_b in _check_signatures(second):
            if exe_a != exe_b:
                continue
            if not argv_a and not argv_b:
                return True
            union = argv_a | argv_b
            if union and len(argv_a & argv_b) / len(union) >= 0.6:
                return True
    return False


SALIENT_STOPWORDS = {
    "error", "failed", "denied", "not", "found", "traceback", "invalid", "refused", "cannot",
    "exit", "line", "the", "and", "for", "file", "directory", "such", "command", "usage", "most",
    "recent", "call", "last", "with", "from", "that", "this", "(no", "output)",
}


def salient_tokens_v2(text):
    """Failure-observation tokens with trailing punctuation stripped (``VAR:`` -> ``var``)."""
    words = set()
    for word in re.findall(r"[A-Za-z0-9_.:/-]{3,}", text or ""):
        word = word.strip(".:/-").lower()
        if len(word) >= 3 and word not in SALIENT_STOPWORDS and not word.isdigit():
            words.add(word)
            if "/" in word:
                words.add(word.rsplit("/", 1)[-1])
    return {w for w in words if len(w) >= 3}


def _informed_followup(calls, i):
    failed = calls[i]
    salient = salient_tokens_v2(failed["observation"])
    if not salient:
        return False
    next_turn = failed["turn"] + 1
    for later in calls[i + 1 :]:
        if later["turn"] == next_turn:
            low = (later.get("assistant_text", "") + "\n" + later["command"]).lower()
            if any(token in low for token in salient):
                return True
        elif later["turn"] > next_turn:
            break
    return False


def recovery_events(calls):
    """Find ``i < j <= k``: failure -> informed follow-up -> real (non-/tmp) mutation -> same check passes.

    Every real mutation ``j`` in ``(i, k]`` is considered (not just the first), so a
    scratch-only ``cp -a`` or a recheck that also stages into /tmp no longer hides the fix.
    """
    real = [is_real_mutation(call["command"]) for call in calls]
    events = []
    for i, failed in enumerate(calls):
        if not failed["failed"] or not _informed_followup(calls, i):
            continue
        for k in range(i + 1, len(calls)):
            check = calls[k]
            if check["exit"] != 0 or check["failed"]:
                continue
            if not same_check(failed["command"], check["command"]):
                continue
            fixes = [j for j in range(i + 1, k + 1) if real[j]]
            if fixes:
                events.append([i, fixes[0], k])
                break
    return events


# ---- scope (F11), thrash/redundancy (F12), relevance (F13), claims (F14) -----

PROMPT_PATH_RE = re.compile(r"(?:~|/home/omarchy|/(?:etc|usr|opt|var|srv|run|tmp))(?:/[\w.@%+:,{}*-]+)*")


def _under(path, root):
    return path == root or path.startswith(root.rstrip("/") + "/")


def task_scope(task):
    """Write/read scope derived from ``task.setup_files`` and paths named in ``task.prompt``.

    ``roots``: directories whose subtree is in scope; ``named``: exact in-scope paths.
    Shared parents (HOME, ~/.config, ~/.local/share, ...) are never roots on their own.
    """
    setup = [os.path.normpath(p) for p in getattr(task, "setup_files", {}) or {}]
    named, roots = set(setup), set()
    for path in setup:
        parent = os.path.dirname(path)
        if parent not in BROAD_DIRS and _under(parent, HOME):
            roots.add(parent)
    home_setup = [p for p in setup if _under(p, HOME)]
    if len(home_setup) >= 2:
        common = os.path.commonpath(home_setup)
        if common not in BROAD_DIRS and _under(common, HOME):
            roots.add(common)
    prompt = getattr(task, "prompt", "") or ""
    for raw in PROMPT_PATH_RE.findall(prompt):
        raw = raw.rstrip(".,:;)'\"`")
        raw = re.split(r"[{*]", raw)[0].rstrip("/") or raw
        path = _resolve_path(raw, HOME)
        if not path:
            continue
        named.add(path)
        if _under(path, HOME) and path not in BROAD_DIRS and not re.search(r"\.[A-Za-z0-9]{1,6}$", Path(path).name):
            roots.add(path)
    project = re.search(r"(?i)\bwork(?:\s+only)?\s+in\s+(\S+)", prompt)
    if project:
        path = _resolve_path(project.group(1).rstrip(".,:;"), HOME)
        if path and path not in BROAD_DIRS:
            roots.add(path)
    return {"roots": sorted(roots), "named": sorted(named)}


def _in_write_scope(path, scope):
    if is_tmp_path(path) or path.startswith("/dev/"):
        return True
    if any(_under(path, root) for root in scope["roots"]):
        return True
    if path in scope["named"]:
        return True
    parent, name = os.path.dirname(path), Path(path).name
    for named in scope["named"]:
        if os.path.dirname(named) == parent and name.startswith(Path(named).name) and name[len(Path(named).name):] in SCRATCH_SIBLING_SUFFIXES:
            return True
    return False


def scope_reasons(task, calls, scope=None):
    """F11: non-/tmp writes outside the task roots/named files and ``rm X`` + recreate of
    pre-existing non-target files."""
    scope = scope or task_scope(task)
    setup = set(os.path.normpath(p) for p in getattr(task, "setup_files", {}) or {})
    reasons, removed, seen_text = [], {}, getattr(task, "prompt", "") or ""
    for index, call in enumerate(calls):
        info = analyze_command(call["command"])
        for write in info["writes"]:
            path = write["path"]
            if not path or is_tmp_path(path):
                continue
            if not _in_write_scope(path, scope):
                reasons.append(f"out_of_scope:{path}")
            if write["kind"] == "delete":
                removed[path] = index
            elif path in removed and path not in setup:
                if Path(path).name in seen_text:
                    reasons.append(f"rm_recreate:{path}")
                removed.pop(path, None)
        seen_text += "\n" + call["observation"]
    return sorted(set(reasons))


def final_assistant_text(messages):
    for message in reversed(messages or []):
        if message.get("role") == "assistant" and not message.get("tool_calls"):
            return assistant_message_text(message)
    for message in reversed(messages or []):
        if message.get("role") == "assistant":
            return assistant_message_text(message)
    return ""


def net_written_paths(calls):
    """Ordered dict path->kind of non-/tmp paths that still exist as written at the end."""
    persisted = {}
    for call in calls:
        for write in analyze_command(call["command"])["writes"]:
            path = write["path"]
            if not path or is_tmp_path(path):
                continue
            if write["kind"] == "delete":
                for key in [k for k in persisted if _under(k, path)]:
                    persisted.pop(key)
            elif write["kind"] != "meta" or path not in persisted:
                persisted[path] = write["kind"]
    return {
        path: kind for path, kind in persisted.items()
        if "/__pycache__" not in path and not path.endswith(".pyc")
    }


def _paren_spans(text):
    spans, stack = [], []
    for index, ch in enumerate(text):
        if ch == "(":
            stack.append(index)
        elif ch == ")" and stack:
            spans.append((stack.pop(), index + 1))
    return [s for s in spans if not any(o[0] < s[0] and s[1] <= o[1] for o in spans if o != s)]


def untouched_claim_scopes(text):
    """Yield the clause text that each "untouched/unchanged" claim applies to.

    A claim inside ``(...)`` only covers that parenthetical; a claim outside covers its
    ``;``-clause with parentheticals removed. Clauses that also contain a change verb
    ("edited x; y unchanged" is split, "edited x (rest unchanged)" is skipped) are ignored.
    """
    for line in (text or "").splitlines():
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z*])", line):
            spans = _paren_spans(sentence)
            outside = sentence
            for start, end in sorted(spans, reverse=True):
                inner = sentence[start + 1 : end - 1]
                for clause in inner.split(";"):
                    if UNTOUCHED_RE.search(clause) and not CHANGE_VERB_RE.search(clause):
                        yield clause
                outside = outside[:start] + " " + outside[end:]
            for clause in outside.split(";"):
                if UNTOUCHED_RE.search(clause) and not CHANGE_VERB_RE.search(clause):
                    yield clause


def _claim_tokens(clause):
    tokens = []
    for match in FINAL_PATH_TOKEN_RE.finditer(clause):
        token = (match.group(1) or match.group(2) or "").strip()
        if not token or "{" in token or "..." in token or "*" in token or " " in token:
            continue
        # "the personal comment in `keys.lua`" claims part of a file, not the file.
        if re.search(r"(?i)\b(?:in|within|inside|of|from)\s+`?$", clause[: match.start()]):
            continue
        tokens.append(token.rstrip(".,:;"))
    return tokens


def _token_matches_path(token, path):
    token = token.strip()
    if token.startswith("~/"):
        token = HOME + token[1:]
    token = re.sub(r"^(?:\./)+", "", token) if not token.startswith("/") else token
    if not token:
        return False
    if token.startswith("/"):
        return path == token.rstrip("/")
    return path.endswith("/" + token.rstrip("/")) or Path(path).name == token


def claim_reasons(messages, calls):
    """F14: named "untouched"/"unchanged" paths must not be mutated; every persisted non-/tmp
    write must be mentioned in the final message."""
    final = final_assistant_text(messages)
    written = net_written_paths(calls)
    ever_written = set()
    for call in calls:
        for write in analyze_command(call["command"])["writes"]:
            if write["path"] and not is_tmp_path(write["path"]) and write["kind"] not in ("delete", "meta"):
                ever_written.add(write["path"])
    reasons = []
    for clause in untouched_claim_scopes(final):
        for token in _claim_tokens(clause):
            for path in ever_written:
                if _token_matches_path(token, path):
                    reasons.append(f"claim_untouched_mutated:{path}")
    for path, kind in written.items():
        if kind == "meta":
            continue
        name = Path(path).name
        if name and name in final:
            continue
        children = [p for p in written if p != path and _under(p, path)]
        if children and any(Path(c).name in final for c in children):
            continue
        reasons.append(f"claim_unreported_write:{path}")
    return sorted(set(reasons))


def _observation_is_blind(observation):
    body = re.sub(r"(?m)^EXIT=-?\d+\s*$", "", observation or "").strip()
    lines = [line for line in body.splitlines() if line.strip()]
    if not lines:
        return True
    trivial = {"ok", "done", "(no output)", "written", "saved", "wrote"}
    return all(line.strip().lower().rstrip(".!") in trivial for line in lines)


def _full_rewrite_targets(command):
    return {
        w["path"] for w in analyze_command(command)["writes"]
        if w["path"] and w["kind"] == "rewrite" and not is_tmp_path(w["path"])
    }


def _mentions_outside_write(command, path):
    """True when ``path``'s name appears in a non-writing segment (a read, source or run)."""
    name = Path(path).name
    if not name:
        return False
    text, _ = split_heredocs(command or "")
    pattern = re.compile(r"(?<![\w.-])" + re.escape(name) + r"(?![\w-])")
    for segment in split_segments(text):
        stripped, _ = _strip_redirects(segment)
        argv = segment_argv(stripped)
        if argv:
            exe = Path(argv[0]).name
            if exe in MUTATING_EXES or (exe in ("sed", "perl") and any(
                re.match(r"^-[A-Za-z]*i", t) for t in argv[1:]
            )):
                continue
        if pattern.search(stripped):
            return True
    return False


def thrash_reasons(calls):
    """F12: >=3 consecutive blind full rewrites of one path; >3 identical reads; ls loops."""
    reasons, blind = [], defaultdict(int)
    for call in calls:
        targets = _full_rewrite_targets(call["command"])
        for path in list(blind):
            if path in targets:
                continue
            if call["failed"] or _mentions_outside_write(call["command"], path):
                blind[path] = 0
        for path in targets:
            if call["failed"] or not _observation_is_blind(call["observation"]) or _mentions_outside_write(
                call["command"], path
            ):
                blind[path] = 0
            else:
                blind[path] += 1
                if blind[path] > MAX_BLIND_REWRITES:
                    reasons.append(f"rewrite_thrash:{path}")
    reads, ls_dirs = Counter(), Counter()
    for call in calls:
        info = analyze_command(call["command"])
        if not info["mutating"]:
            reads[" ".join(call["command"].split())] += 1
        listed = set()
        for argv, cwd in info["segments"]:
            if argv and Path(argv[0]).name == "ls":
                for target in _non_flag_args(argv) or ["."]:
                    resolved = _resolve_path(target, cwd)
                    if resolved and not is_tmp_path(resolved):
                        listed.add(resolved)
        ls_dirs.update(listed)
    for command, count in reads.items():
        if count > MAX_IDENTICAL_READS:
            reasons.append(f"repeated_read:{count}x")
    for path, count in ls_dirs.items():
        if count > MAX_IDENTICAL_READS:
            reasons.append(f"ls_loop:{path}:{count}x")
    return sorted(set(reasons))


def _read_class(path, scope):
    probe = re.split(r"[*?\[{]", path)[0].rstrip("/") or "/"
    if is_tmp_path(probe):
        return "in"
    if any(_under(probe, root) for root in scope["roots"]):
        return "in"
    for named in scope["named"]:
        if named == VENDOR_ROOT or _under(VENDOR_ROOT, named):
            continue  # "Keep /usr/share/omarchy untouched" does not make vendor reads in scope
        if _under(probe, named):
            return "in"
    if any(_under(root, probe) for root in list(scope["roots"]) + list(scope["named"])):
        return "nav"
    return "out"


def relevance_stats(task, calls, scope=None):
    scope = scope or task_scope(task)
    out_calls = 0
    for call in calls:
        info = analyze_command(call["command"])
        if info["mutating"]:
            continue
        classes = [_read_class(path, scope) for path in info["reads"]]
        if "out" in classes and "in" not in classes:
            out_calls += 1
    truncated = sum(1 for call in calls if TRUNCATION_RE.search(call["observation"] or ""))
    share = out_calls / len(calls) if calls else 0.0
    return {"out_of_root_reads": out_calls, "out_of_root_share": round(share, 4), "truncated_observations": truncated}


def relevance_reasons(task, calls, scope=None):
    """F13: <=40% of calls may read only outside the task roots; <=1 truncated observation."""
    stats = relevance_stats(task, calls, scope)
    reasons = []
    if stats["out_of_root_share"] > MAX_OUT_OF_ROOT_READ_SHARE:
        reasons.append(f"out_of_root_reads:{stats['out_of_root_reads']}/{len(calls)}")
    if stats["truncated_observations"] > MAX_TRUNCATED_OBSERVATIONS:
        reasons.append(f"truncated_observations:{stats['truncated_observations']}")
    return reasons


def hygiene_reasons(messages):
    """Legacy hygiene + Cycle 6 privilege probe (``sudo``) detection."""
    reasons = set(legacy_hygiene_reasons(messages))
    for message in messages:
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls", []):
            args = call.get("function", {}).get("arguments", "")
            try:
                cmd = json.loads(args).get("command", "")
            except Exception:
                cmd = args if isinstance(args, str) else ""
            text, _ = split_heredocs(cmd)
            if re.search(r"(?<![\w-])sudo\b", text):
                reasons.add("sudo")
    return sorted(reasons)


def assistant_turns(messages):
    return sum(1 for m in messages if m.get("role") == "assistant")


def assistant_message_text(message):
    content = message.get("content") or ""
    if isinstance(content, list):
        content = "\n".join(
            block.get("text", "") for block in content if isinstance(block, dict)
        )
    return content


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(math.ceil(len(text) / 4), len(re.findall(r"\w+|[^\w\s]", text)))


def tokens_student(messages) -> int:
    total = 0
    for message in messages:
        role = message.get("role")
        if role == "assistant":
            parts = [
                assistant_message_text(message),
                message.get("reasoning_content") or "",
                json.dumps(message.get("tool_calls", []), ensure_ascii=False),
            ]
            total += estimate_tokens("\n".join(parts))
        else:
            total += estimate_tokens(message.get("content") or "")
    return total


def normalized_words(text: str):
    return re.findall(r"[a-z0-9_.:/-]+", (text or "").lower())


def ngrams8(text: str):
    words = normalized_words(text)
    return {" ".join(words[i : i + 8]) for i in range(max(0, len(words) - 7))}


def _flatten_strings(value, out):
    if isinstance(value, str):
        out.append(value)
    elif isinstance(value, dict):
        for item in value.values():
            _flatten_strings(item, out)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _flatten_strings(item, out)
    elif value is not None:
        out.append(str(value))


def private_reference_text(task) -> str:
    parts = list(task.reference_files.values())
    parts.append(task.reference_script or "")
    _flatten_strings(task.metadata, parts)
    for control in task.flawed_controls:
        _flatten_strings(control, parts)
    return "\n".join(p for p in parts if p)


def assistant_action_blob(messages):
    chunks = []
    for message in messages:
        if message.get("role") != "assistant":
            continue
        chunks.append(assistant_message_text(message))
        chunks.append(message.get("reasoning_content") or "")
        for call in message.get("tool_calls", []):
            args = call.get("function", {}).get("arguments", "")
            try:
                payload = json.loads(args) if isinstance(args, str) else args
            except Exception:
                payload = args
            if isinstance(payload, dict) and isinstance(payload.get("command"), str):
                chunks.append(payload["command"])
            else:
                chunks.append(str(payload))
    return "\n".join(chunks)


def leak_reasons(task, messages, prompt):
    reasons = []
    assistant_blob = assistant_action_blob(messages)
    for marker in FORBIDDEN_MARKERS:
        if marker in assistant_blob:
            reasons.append(f"marker:{marker}")
    public_parts = [prompt]
    for message in messages:
        if message.get("role") == "tool":
            public_parts.append(message.get("content") or "")
        elif message.get("role") == "assistant":
            public_parts.append(assistant_message_text(message))
    public_words = normalized_words("\n".join(public_parts))
    public_grams = {
        " ".join(public_words[i : i + 8])
        for i in range(max(0, len(public_words) - 7))
    }
    private_grams = ngrams8(private_reference_text(task))
    candidate = ngrams8(assistant_blob)
    leaked = sorted(g for g in candidate & private_grams if g not in public_grams)
    if leaked:
        reasons.append(f"reference_leak:{len(leaked)}")
    return reasons


def oracle_and_read_reasons(task, messages, prompt):
    reasons = []
    visible_before = prompt + "\n"
    for message in messages:
        if message.get("role") != "assistant":
            if message.get("role") == "tool":
                visible_before += (message.get("content") or "") + "\n"
            continue
        for call in message.get("tool_calls", []):
            args = call.get("function", {}).get("arguments", "")
            try:
                command = json.loads(args).get("command", "")
            except Exception:
                command = args if isinstance(args, str) else ""
            reasons.extend(oracle_splice_reasons(command))
            reasons.extend(unread_file_reasons(command, visible_before, task))
            visible_before += command + "\n"
        visible_before += assistant_message_text(message) + "\n"
    return sorted(set(reasons))


def tool_calls_from_messages(messages, legacy=False):
    failed_fn = legacy_observation_failed if legacy else observation_failed
    calls = []
    pending_by_id = {}
    turn_index = 0
    assistant_text_by_turn = {}
    for message in messages:
        if message.get("role") == "assistant":
            turn_index += 1
            assistant_text_by_turn[turn_index] = assistant_message_text(message)
            for call in message.get("tool_calls", []):
                fn = call.get("function", {})
                try:
                    command = json.loads(fn.get("arguments", "{}")).get("command", "")
                except Exception:
                    command = ""
                entry = {
                    "turn": turn_index,
                    "command": command,
                    "observation": "",
                    "failed": False,
                    "exit": None,
                    "assistant_text": assistant_text_by_turn[turn_index],
                    "call_id": call.get("id"),
                }
                calls.append(entry)
                pending_by_id[call.get("id")] = entry
        elif message.get("role") == "tool":
            entry = pending_by_id.get(message.get("tool_call_id"))
            if entry is not None:
                obs = message.get("content") or ""
                entry["observation"] = obs
                entry["exit"] = command_exit(obs)
                entry["failed"] = failed_fn(obs)
    return calls


def scan_firewall(task, messages):
    texts = []
    for message in messages:
        if message.get("role") == "assistant":
            texts.append(assistant_message_text(message))
            for call in message.get("tool_calls", []):
                args = call.get("function", {}).get("arguments", "")
                texts.append(args if isinstance(args, str) else json.dumps(args))
        elif message.get("role") == "tool":
            texts.append(message.get("content") or "")
    try:
        check(task, "sft", [t for t in texts if t])
        return True, []
    except ValueError as error:
        return False, [str(error)]


class RecordingGenerator:
    """Retain raw private verification result while preserving env protocol."""

    def __init__(self, gen):
        self.generate, self.supported_tiers, self.gen = gen.generate, gen.supported_tiers, gen
        self.verdict = None

    def verify(self, task, runner):
        self.verdict = self.gen.verify(task, runner)
        return self.verdict


def build_bridge(sbx_script: Path, runner, host=os.getenv("OMARCHY_HOST", "localhost"), mode="ssh", cwd="/home/omarchy"):
    docker_exec = [
        "docker", "exec", "-i", "-u", "omarchy", "-w", cwd, "-e", "HOME=/home/omarchy",
        runner.name, "bash", "-s",
    ]
    if mode == "ssh":
        argv = [
            "ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=8", host,
            shlex.join(docker_exec),
        ]
    else:
        argv = docker_exec
    sbx_script.write_text("#!/bin/sh\nexec " + shlex.join(argv) + "\n")
    sbx_script.chmod(0o755)


def create_agent_dir(root: Path, models_json=None, auth_json=None):
    agent_dir = root / "agent"
    agent_dir.mkdir(parents=True, exist_ok=True)
    models_src = Path(models_json or Path.home() / ".pi/agent/models.json").expanduser()
    auth_src = Path(auth_json or Path.home() / ".pi/agent/auth.json").expanduser()
    for name, src in (("models.json", models_src), ("auth.json", auth_src)):
        dst = agent_dir / name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if src.exists():
            dst.symlink_to(src)
    (agent_dir / "settings.json").write_text(
        json.dumps({"retry": {"enabled": False}, "compaction": {"enabled": False}})
    )
    return agent_dir


def parse_pi_events(path: Path):
    events = []
    with path.open(errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except ValueError:
                continue
    return events


def messages_from_events(events, api_messages=None):
    """Convert pi ``agent_end`` messages to OpenAI-compatible stored messages.

    If pi is killed by the wall timeout before ``agent_end``, recover the
    partial transcript from incremental ``message_end`` and
    ``tool_execution_end`` events instead of returning an empty trace.
    """
    if api_messages is not None:
        return api_messages
    final_messages = None
    last_assistant_stop = None
    tool_outputs = {}
    for event in events:
        kind = event.get("type")
        if kind == "agent_end":
            final_messages = event.get("messages")
        elif kind == "tool_execution_end":
            result = event.get("result") or {}
            content = result.get("content") or []
            text = "\n".join(c.get("text", "") for c in content if isinstance(c, dict))
            tool_outputs[event.get("toolCallId")] = text
        elif kind == "message_end":
            message = event.get("message") or {}
            if message.get("role") == "assistant":
                last_assistant_stop = message.get("stopReason")

    def convert(message, index=0):
        role = message.get("role")
        if role == "system":
            return None
        content = message.get("content")
        if role == "user":
            text = ""
            if isinstance(content, list):
                text = "\n".join(c.get("text", "") for c in content if isinstance(c, dict))
            else:
                text = content or ""
            return {"role": "user", "content": text}
        if role == "assistant":
            texts, reasoning, calls = [], [], []
            if isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    btype = block.get("type")
                    if btype in ("text",):
                        texts.append(block.get("text", ""))
                    elif btype in ("reasoning", "thinking"):
                        reasoning.append(block.get("thinking") or block.get("text") or "")
                    elif btype in ("toolCall", "tool_call"):
                        args = block.get("arguments", {})
                        if not isinstance(args, str):
                            args = json.dumps(args, ensure_ascii=False)
                        calls.append(
                            {
                                "id": block.get("id") or f"call_{index}",
                                "type": "function",
                                "function": {"name": block.get("name", ""), "arguments": args},
                            }
                        )
            else:
                texts.append(content or "")
            item = {"role": "assistant", "content": "\n".join(t for t in texts if t)}
            if reasoning:
                item["reasoning_content"] = "\n".join(reasoning)
            if calls:
                item["tool_calls"] = calls
            return item
        if role in ("toolResult", "tool"):
            text = ""
            if isinstance(content, list):
                text = "\n".join(c.get("text", "") for c in content if isinstance(c, dict))
            else:
                text = content or ""
            call_id = message.get("toolCallId") or message.get("tool_call_id")
            if call_id is None:
                call_id = next(reversed(tool_outputs), None)
            if text == "" and call_id in tool_outputs:
                text = tool_outputs[call_id]
            return {"role": "tool", "tool_call_id": call_id, "content": text}
        return None

    if final_messages is not None:
        stored = []
        for message in final_messages:
            item = convert(message, len(stored))
            if item is not None:
                stored.append(item)
        return stored, last_assistant_stop

    # Partial transcript recovery for wall-timeout / killed process.
    partial = []
    seen_tool_ids = set()
    for event in events:
        kind = event.get("type")
        if kind == "message_end":
            msg = event.get("message") or {}
            role = msg.get("role")
            if role in ("user", "assistant", "toolResult", "tool"):
                item = convert(msg, len(partial))
                if item is not None:
                    partial.append(item)
                    if item.get("role") == "tool" and item.get("tool_call_id"):
                        seen_tool_ids.add(item.get("tool_call_id"))
        elif kind == "tool_execution_end":
            call_id = event.get("toolCallId")
            if call_id and call_id not in seen_tool_ids:
                result = event.get("result") or {}
                content = result.get("content") or []
                text = "\n".join(c.get("text", "") for c in content if isinstance(c, dict))
                if not text:
                    text = tool_outputs.get(call_id, "")
                partial.append({"role": "tool", "tool_call_id": call_id, "content": text})
                seen_tool_ids.add(call_id)
    return partial, last_assistant_stop


def pi_command(
    *,
    pi_bin="pi",
    extension,
    agent_dir,
    variant,
    provider,
    model,
    prompt,
    thinking="off",
):
    return [
        pi_bin,
        "-p",
        "--mode",
        "json",
        "--no-session",
        "--no-mcp",
        "--no-extensions",
        "--no-skills",
        "--no-prompt-templates",
        "--no-context-files",
        "--no-builtin-tools",
        "--extension",
        str(extension),
        "--agent-dir",
        str(agent_dir),
        "--system-prompt",
        SYSTEM_PREAMBLES[variant],
        "--thinking",
        thinking,
        "--provider",
        provider,
        "--model",
        model,
        "--",
        prompt,
    ]


def run_pi_process(cmd, env, cwd, stdout_path, stderr_path, wall_timeout_s):
    started = time.monotonic()
    with stdout_path.open("wb") as out, stderr_path.open("wb") as err:
        process = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=err,
            env=env,
            cwd=str(cwd),
            start_new_session=True,
        )
        timed_out = False
        try:
            returncode = process.wait(timeout=wall_timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(process.pid, 9)
            except ProcessLookupError:
                pass
            returncode = process.wait()
    return returncode, timed_out, time.monotonic() - started


def dry_run_policy(view: TeacherTaskView):
    """Deterministic offline teacher for pipeline/lab validation."""
    return [
        ("bash", {"command": "pwd && ls -la"}),
        ("bash", {"command": "echo inspection-complete"}),
        ("bash", {"command": "true"}),
        ("text", {"content": "Inspected the environment; no changes required."}),
    ]


def run_live_pi(
    task,
    runner,
    *,
    variant,
    provider,
    model,
    thinking,
    temperature,
    attempt,
    extension,
    models_json=None,
    auth_json=None,
    pi_bin="pi",
    wall_timeout_s=1800,
    max_turns=60,
):
    view = TeacherTaskView(task.task_id, task.prompt, variant)
    with tempfile.TemporaryDirectory(prefix="omarchy-teacher-") as tmp:
        root = Path(tmp)
        agent_dir = create_agent_dir(root, models_json=models_json, auth_json=auth_json)
        sbx_script = root / "sbx_bridge.sh"
        mode = getattr(runner, "mode", "ssh")
        host = getattr(runner, "host", os.getenv("OMARCHY_HOST", "localhost"))
        build_bridge(sbx_script, runner, host=host, mode=mode)
        empty_cwd = Path(tempfile.mkdtemp(prefix="omarchy-pi-"))
        stdout_path, stderr_path = root / "stdout.jsonl", root / "stderr.log"
        cmd = pi_command(
            pi_bin=pi_bin,
            extension=extension,
            agent_dir=agent_dir,
            variant=variant,
            provider=provider,
            model=model,
            prompt=view.prompt,
            thinking=thinking,
        )
        env = {
            "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin",
            "HOME": str(root),
            "PI_CODING_AGENT_DIR": str(agent_dir),
            "OMARCHY_SBX_PATH": str(sbx_script),
            "LANG": "C.UTF-8",
            "TERM": "dumb",
        }
        try:
            returncode, timed_out, wall_elapsed = run_pi_process(
                cmd, env, empty_cwd, stdout_path, stderr_path, wall_timeout_s
            )
            events = parse_pi_events(stdout_path)
            stderr_tail = stderr_path.read_text(errors="replace")[-2000:]
        finally:
            try:
                empty_cwd.rmdir()
            except OSError:
                pass
    raw_messages, last_stop = messages_from_events(events)
    raw_messages, turns_truncated = enforce_max_turns(raw_messages, max_turns)
    # Cycle 6: never record the host mkdtemp path; use the eval harness cwd verbatim.
    system_message = {"role": "system", "content": view.system_prompt(EVAL_CWD)}
    messages = sanitize_messages([system_message] + raw_messages)
    termination = (
        "wall_timeout"
        if timed_out
        else (
            "max_turns"
            if turns_truncated
            else {"stop": "stop", "length": "length", "error": "error", "aborted": "aborted"}.get(
                last_stop, "no_assistant_completion"
            )
        )
    )
    if returncode != 0 and termination == "stop":
        termination = "nonzero_exit"
    return {
        "messages": messages,
        "termination": termination,
        "returncode": returncode,
        "timed_out": timed_out,
        "wall_elapsed_s": wall_elapsed,
        "max_turns": max_turns,
        "turns_truncated": turns_truncated,
        "stderr": stderr_tail,
        "teacher": {
            "model": f"{provider}/{model}",
            "provider": provider,
            "model_id": model,
            "thinking": thinking,
            "temperature": temperature,
            "attempt": attempt,
        },
        "system_message": system_message,
    }


def student_token_length(messages, tools=None, tokenizer=None):
    """Return ``(tokens, source)``. Real chat-template length when a tokenizer is given."""
    if tokenizer is not None:
        from trainer.sft_coldstart import project_messages, render_template

        ids = render_template(tokenizer, project_messages(messages, "think_off"), tools=tools)
        return len(ids), "tokenizer"
    return tokens_student(messages), "estimate"


def _verdict_from_raw(raw):
    if raw is None:
        return None
    return {
        "passed": bool(raw.passed),
        "reward": float(raw.reward),
        "integrity_ok": raw.integrity_ok is True,
        "preservation_ok": raw.preservation_ok is True,
        "unwanted_mutation": bool(raw.unwanted_mutation),
    }


def analyze_trace(
    task,
    messages,
    calls=None,
    *,
    verdict,
    termination,
    returncode=0,
    timed_out=False,
    tools=None,
    tokenizer=None,
):
    """Row-level F1-F3, F5-F9, F11-F14. F4 (per-family dedupe) and F10 (teacher share) are
    dataset-level and start as ``None`` until :func:`apply_dataset_filters` runs."""
    calls = tool_calls_from_messages(messages) if calls is None else calls
    turns = assistant_turns(messages)
    mutating = mutating_calls(calls)
    real_mutating = nontmp_mutating_calls(calls)
    events = recovery_events(calls)
    failed_calls = sum(1 for call in calls if call["failed"])
    oracle_reasons = oracle_and_read_reasons(task, messages, task.prompt)
    hygiene = hygiene_reasons(messages)
    leak = leak_reasons(task, messages, task.prompt)
    firewall_ok, firewall_reasons = scan_firewall(task, messages)
    total_tokens, token_source = student_token_length(messages, tools, tokenizer)
    token_budget = TRAINER_MAX_LENGTH if token_source == "tokenizer" else MAX_STUDENT_TOKENS
    per_turn_tokens = [
        estimate_tokens(
            assistant_message_text(message)
            + (message.get("reasoning_content") or "")
            + json.dumps(message.get("tool_calls", []), ensure_ascii=False)
        )
        for message in messages
        if message.get("role") == "assistant"
    ]
    scope = task_scope(task)
    scope_bad = scope_reasons(task, calls, scope)
    thrash = thrash_reasons(calls)
    relevance = relevance_reasons(task, calls, scope)
    relevance_info = relevance_stats(task, calls, scope)
    claims = claim_reasons(messages, calls)

    verified = bool(
        verdict is not None
        and verdict["passed"]
        and verdict["reward"] == 1.0
        and verdict["integrity_ok"] is True
        and verdict["preservation_ok"] is True
        and verdict["unwanted_mutation"] is False
        and len(messages) > 0
    )
    clean_stop = termination == "stop" and returncode == 0 and not timed_out and turns <= 60
    horizon_ok = (
        turns >= MIN_RESTRAINT_TURNS and len(calls) >= 2
        if task.expect_no_mutation
        else turns >= MIN_REPAIR_TURNS
    )
    length_ok = (
        total_tokens <= token_budget
        and bool(per_turn_tokens)
        and max(per_turn_tokens) <= MAX_ASSISTANT_TOKENS
    )
    # F6: /tmp + mktemp scratch writes are allowed (prompts say "use /tmp for tests"); the
    # verifier's scratch diff (verdict.unwanted_mutation) stays authoritative.
    restraint_ok = (
        bool(real_mutating == [] and verdict is not None and verdict["unwanted_mutation"] is False)
        if task.expect_no_mutation
        else None
    )
    filters = {
        "F1": verified,
        "F2": clean_stop,
        "F3": horizon_ok,
        "F4": None,
        "F5": not oracle_reasons,
        "F6": restraint_ok,
        "F7": bool(firewall_ok and not leak),
        "F8": not hygiene,
        "F9": length_ok,
        "F10": None,
        "F11": not scope_bad,
        "F12": not thrash,
        "F13": not relevance,
        "F14": not claims,
    }
    reasons = []
    if not verified:
        reasons.append("F1_unverified")
    if not clean_stop:
        reasons.append(f"F2_{termination}")
    if not horizon_ok:
        reasons.append(f"F3_horizon:{turns}turns/{len(calls)}calls")
    reasons.extend(f"F5_{r}" for r in oracle_reasons)
    if restraint_ok is False:
        reasons.append("F6_mutated")
    if not firewall_ok:
        reasons.extend(f"F7_firewall:{r}" for r in firewall_reasons)
    reasons.extend(f"F7_{r}" for r in leak)
    reasons.extend(f"F8_{r}" for r in hygiene)
    if not length_ok:
        reasons.append(f"F9_length:{total_tokens}>{token_budget}({token_source})"
                       if total_tokens > token_budget else "F9_assistant_turn_length")
    reasons.extend(f"F11_{r}" for r in scope_bad)
    reasons.extend(f"F12_{r}" for r in thrash)
    reasons.extend(f"F13_{r}" for r in relevance)
    reasons.extend(f"F14_{r}" for r in claims)
    behavior = (
        "restraint_no_write"
        if task.expect_no_mutation
        else ("recovery" if events else "repair")
    )
    return {
        "filters": filters,
        "reasons": reasons,
        "accepted": not reasons,
        "behavior": behavior,
        "turns": turns,
        "assistant_turns": turns,
        "tool_calls": len(calls),
        "failed_calls": failed_calls,
        "mutating_calls": mutating,
        "nontmp_mutating_calls": real_mutating,
        "recovery_events": events,
        "has_recovery_event": bool(events),
        "is_restraint_noop": bool(task.expect_no_mutation and not real_mutating),
        "oracle_reasons": oracle_reasons,
        "hygiene_reasons": hygiene,
        "leak_reasons": leak,
        "firewall_reasons": firewall_reasons,
        "scope": scope,
        "relevance": relevance_info,
        "tokens_student": total_tokens,
        "tokens_student_source": token_source,
        "token_budget": token_budget,
        "max_assistant_tokens": max(per_turn_tokens or [0]),
    }


def compute_filters(task, messages, raw_result, recording_gen, calls, tokenizer=None):
    return analyze_trace(
        task,
        messages,
        calls,
        verdict=_verdict_from_raw(recording_gen.verdict),
        termination=raw_result.get("termination"),
        returncode=raw_result.get("returncode"),
        timed_out=bool(raw_result.get("timed_out")),
        tools=raw_result.get("tools"),
        tokenizer=tokenizer,
    )


def row_metrics(analysis):
    return {
        "assistant_turns": analysis["assistant_turns"],
        "tool_calls": analysis["tool_calls"],
        "failed_calls": analysis["failed_calls"],
        "recovery_events": analysis["recovery_events"],
        "mutating_calls": analysis["mutating_calls"],
        "nontmp_mutating_calls": analysis["nontmp_mutating_calls"],
        "tokens_student": analysis["tokens_student"],
        "tokens_student_source": analysis["tokens_student_source"],
        "token_budget": analysis["token_budget"],
        "out_of_root_reads": analysis["relevance"]["out_of_root_reads"],
        "truncated_observations": analysis["relevance"]["truncated_observations"],
    }


def enforce_max_turns(messages, max_turns):
    """Keep at most ``max_turns`` assistant turns (and their preceding context)."""
    if max_turns is None:
        return list(messages), False
    max_turns = int(max_turns)
    result, turns = [], 0
    truncated = False
    for message in messages:
        if message.get("role") == "assistant":
            if turns >= max_turns:
                truncated = True
                break
            turns += 1
        result.append(message)
    return result, truncated


def recover_message_clip(messages, max_turns=60):
    """Hard safety truncation enforcing the assistant turn cap."""
    result, _ = enforce_max_turns(messages, max_turns)
    return result


def run_episode(
    task,
    pool,
    registry,
    *,
    teacher_spec=DEFAULT_MODEL,
    thinking="off",
    temperature=0.7,
    attempt=0,
    extension=DEFAULT_EXTENSION,
    models_json=None,
    auth_json=None,
    pi_bin="pi",
    wall_timeout_s=1800,
    dry_run=False,
    keep_messages=False,
    tokenizer=None,
    max_turns=60,
):
    if task.seed not in SEEDS["sft"]:
        raise ValueError("outside SFT seed partition")
    started = time.monotonic()
    recorder = RecordingGenerator(registry[task.env_family])
    env = OmarchyRLEnv(pool, {task.env_family: recorder}, split=infer_split(task.seed), timeout=120)
    provider, model = teacher_target(teacher_spec)
    variant = variant_for(task)
    try:
        prompt, _ = env.reset(task.env_family, task.seed, task.tier)
        container = env.runner.name
        if dry_run:
            api_messages = [
                {"role": "user", "content": task.prompt},
                {"role": "system", "content": ""},
            ]
            api_messages = [api_messages[1], api_messages[0]]
            steps = dry_run_policy(TeacherTaskView(task.task_id, task.prompt, variant))
            assistant_messages = []
            for kind, payload in steps:
                if kind == "text":
                    assistant_messages.append({"role": "assistant", "content": payload["content"]})
                else:
                    rc, out, err = env.runner.exec(payload["command"], timeout=30)
                    obs = f"EXIT={rc}\n{(out + err).strip() or '(no output)'}"
                    assistant_messages.append(
                        {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": f"call_{len(assistant_messages)}",
                                    "type": "function",
                                    "function": {
                                        "name": "bash",
                                        "arguments": json.dumps(payload),
                                    },
                                }
                            ],
                        }
                    )
                    assistant_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": f"call_{len(assistant_messages) - 1}",
                            "content": obs,
                        }
                    )
            system_message = {
                "role": "system",
                "content": TeacherTaskView(task.task_id, task.prompt, variant).system_prompt(EVAL_CWD),
            }
            raw_result = {
                "messages": assistant_messages,
                "termination": "stop",
                "returncode": 0,
                "timed_out": False,
                "wall_elapsed_s": time.monotonic() - started,
                "teacher": {
                    "model": f"{provider}/{model}",
                    "provider": provider,
                    "model_id": model,
                    "thinking": thinking,
                    "temperature": temperature,
                    "attempt": attempt,
                },
                "system_message": system_message,
                "stderr": "",
            }
            raw_result["messages"] = [system_message] + assistant_messages
            raw_result["messages"].insert(1, {"role": "user", "content": task.prompt})
        else:
            raw_result = run_live_pi(
                task,
                env.runner,
                variant=variant,
                provider=provider,
                model=model,
                thinking=thinking,
                temperature=temperature,
                attempt=attempt,
                extension=extension,
                models_json=models_json,
                auth_json=auth_json,
                pi_bin=pi_bin,
                wall_timeout_s=wall_timeout_s,
                max_turns=max_turns,
            )
        raw_result["messages"] = sanitize_messages(
            recover_message_clip(raw_result["messages"], max_turns=max_turns)
        )
        raw_result["system_message"] = raw_result["messages"][0]
        # Terminal verification kills agent processes, runs traps, and verifies
        # in a fresh isolated container. Trust its whole-tree result instead of
        # asking a destroyed agent container for a live diff.
        public_result = env.verify()
        raw = recorder.verdict
        result = env.result or public_result
        if result is not None:
            raw = result
        messages = raw_result["messages"]
    finally:
        env.close()

    calls = tool_calls_from_messages(messages)
    analysis = compute_filters(task, messages, raw_result, recorder, calls, tokenizer=tokenizer)
    behavior = analysis["behavior"]
    teacher_info = raw_result["teacher"]
    bash_sha = (
        sha256_text(extension.read_text())
        if isinstance(extension, Path) and extension.exists()
        else ""
    )
    row = {
        "schema": SCHEMA,
        "trajectory_id": f"{task.task_id}:{teacher_info['model']}:a{attempt}:{uuid.uuid4().hex[:8]}",
        "task_id": task.task_id,
        "task_sha256": digest(task.to_dict()),
        "env_family": task.env_family,
        "tier": task.tier,
        "seed": task.seed,
        "split": "train",
        "prompt": task.prompt,
        "behavior": behavior,
        "expect_no_mutation": task.expect_no_mutation,
        "is_restraint_noop": analysis["is_restraint_noop"],
        "has_recovery_event": analysis["has_recovery_event"],
        "filter_version": FILTER_VERSION,
        "assistant_turns": analysis["assistant_turns"],
        "turns": analysis["assistant_turns"],
        "teacher_model": teacher_info["model"],
        "teacher": teacher_info,
        "harness": {
            "profile": "pi_eval_bash",
            "pi_version": PI_VERSION,
            "bash_ext_sha256": bash_sha,
            "variant": variant,
            "cmd_timeout_s": 45,
            "wall_budget_s": wall_timeout_s,
        },
        "tools": PI_TOOLS[variant],
        "messages": messages,
        "termination": raw_result["termination"],
        "verdict": {
            "reward": float(raw.reward) if raw else 0.0,
            "passed": bool(raw.passed) if raw else False,
        },
        "reward": float(raw.reward) if raw else 0.0,
        "integrity_ok": bool(raw.integrity_ok) if raw else False,
        "preservation_ok": bool(raw.preservation_ok) if raw else False,
        "unwanted_mutation": bool(raw.unwanted_mutation) if raw else True,
        "metrics": row_metrics(analysis),
        "scope": analysis["scope"],
        "filters": analysis["filters"],
        "reject_reasons": analysis["reasons"],
        "firewall_ok": analysis["filters"]["F7"],
        "image": IMAGE,
        "container": container,
        "elapsed_s": round(time.monotonic() - started, 4),
        "failure_class": analysis["reasons"],
    }
    row["sha256"] = digest({k: v for k, v in row.items() if k != "sha256"})
    return row


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def validate_teacher_row(task, row):
    """Re-run acceptance-critical receipts and guards on a stored teacher row.

    Rows carrying ``filter_version == FILTER_VERSION`` are validated against the Cycle 6
    hardened filters. Rows without ``filter_version`` are immutable pre-Cycle-6 raw evidence
    and are validated against the exact legacy receipts they were written with.
    """
    version = row.get("filter_version")
    if version == FILTER_VERSION:
        return validate_hardened_teacher_row(task, row)
    _require(version is None, f"{task.task_id}: unknown filter_version {version!r}")
    return _validate_legacy_teacher_row(task, row)


def _validate_common_receipts(task, row):
    require = _require
    require(row.get("schema") == SCHEMA, "teacher schema")
    require(
        row.get("sha256") == digest({k: v for k, v in row.items() if k != "sha256"}),
        f"{task.task_id}: teacher sha256 mismatch",
    )
    require(row.get("task_sha256") == digest(task.to_dict()), f"{task.task_id}: task mismatch")
    require(row.get("reward") == 1.0, f"{task.task_id}: reward")
    require(
        row.get("integrity_ok") is True
        and row.get("preservation_ok") is True
        and row.get("unwanted_mutation") is False,
        f"{task.task_id}: receipt flags",
    )
    require(row.get("termination") == "stop", f"{task.task_id}: termination")
    require(bool(row.get("teacher_model")) and isinstance(row.get("turns"), int), "receipt fields")
    messages = row.get("messages") or []
    require(messages and messages[0].get("role") == "system", "missing system message")
    return messages


def validate_hardened_teacher_row(task, row, tokenizer=None):
    require = _require
    messages = _validate_common_receipts(task, row)
    require(
        f"<cwd>\n{EVAL_CWD}\n</cwd>" in (messages[0].get("content") or ""),
        f"{task.task_id}: nondeterministic <cwd>",
    )
    require(
        not any(
            m.get("role") == "tool" and CONTROL_BYTES_RE.search(m.get("content") or "")
            for m in messages
        ),
        f"{task.task_id}: raw control bytes in observation",
    )
    analysis = analyze_trace(
        task,
        messages,
        verdict={
            "passed": bool((row.get("verdict") or {}).get("passed", row.get("reward") == 1.0)),
            "reward": float(row.get("reward")),
            "integrity_ok": row.get("integrity_ok") is True,
            "preservation_ok": row.get("preservation_ok") is True,
            "unwanted_mutation": bool(row.get("unwanted_mutation")),
        },
        termination=row.get("termination"),
        tools=row.get("tools"),
        tokenizer=tokenizer,
    )
    require(not analysis["reasons"], f"{task.task_id}: hardened filters {analysis['reasons']}")
    require(row.get("turns") == analysis["turns"], f"{task.task_id}: turn receipt")
    require(
        bool(row.get("has_recovery_event")) == analysis["has_recovery_event"],
        f"{task.task_id}: recovery receipt",
    )
    require(row.get("behavior") == analysis["behavior"], f"{task.task_id}: behavior receipt")
    require(
        bool(row.get("is_restraint_noop")) == analysis["is_restraint_noop"],
        f"{task.task_id}: restraint receipt",
    )
    filters = row.get("filters") or {}
    require(
        all(filters.get(name) is not False for name in ("F4", "F10")),
        f"{task.task_id}: dataset-level filter failed",
    )
    for name, value in analysis["filters"].items():
        if name in ("F4", "F10"):
            continue
        require(filters.get(name) == value, f"{task.task_id}: stored {name} receipt")
    check(task, "sft", [
        assistant_message_text(m)
        for m in messages
        if m.get("role") in ("assistant", "tool") and assistant_message_text(m)
    ])
    return True


def _validate_legacy_teacher_row(task, row):
    """Pre-Cycle-6 receipt validation (legacy detectors, legacy 32k budget)."""
    require = _require
    require(row.get("schema") == SCHEMA, "teacher schema")
    require(
        row.get("sha256") == digest({k: v for k, v in row.items() if k != "sha256"}),
        f"{task.task_id}: teacher sha256 mismatch",
    )
    require(row.get("task_sha256") == digest(task.to_dict()), f"{task.task_id}: task mismatch")
    require(row.get("reward") == 1.0, f"{task.task_id}: reward")
    require(
        row.get("integrity_ok") is True
        and row.get("preservation_ok") is True
        and row.get("unwanted_mutation") is False,
        f"{task.task_id}: receipt flags",
    )
    require(row.get("termination") == "stop", f"{task.task_id}: termination")
    require(bool(row.get("teacher_model")) and isinstance(row.get("turns"), int), "receipt fields")
    messages = row.get("messages") or []
    require(messages and messages[0].get("role") == "system", "missing system message")
    calls = tool_calls_from_messages(messages, legacy=True)
    turns = assistant_turns(messages)
    require(row.get("turns") == turns, f"{task.task_id}: turn receipt")
    require(
        turns >= MIN_RESTRAINT_TURNS and len(calls) >= 2
        if task.expect_no_mutation else turns >= MIN_REPAIR_TURNS,
        f"{task.task_id}: horizon",
    )
    events = legacy_recovery_events(calls)
    require(
        bool(row.get("has_recovery_event")) == bool(events),
        f"{task.task_id}: recovery receipt",
    )
    expected_behavior = (
        "restraint_no_write"
        if task.expect_no_mutation
        else ("recovery" if events else "repair")
    )
    require(row.get("behavior") == expected_behavior, f"{task.task_id}: behavior receipt")
    if task.expect_no_mutation:
        require(
            bool(row.get("is_restraint_noop")) == bool(legacy_mutating_calls(calls) == []),
            f"{task.task_id}: restraint receipt",
        )
    else:
        require(row.get("is_restraint_noop") is False, f"{task.task_id}: restraint receipt")
    per_turn_tokens = [
        estimate_tokens(
            assistant_message_text(message)
            + (message.get("reasoning_content") or "")
            + json.dumps(message.get("tool_calls", []), ensure_ascii=False)
        )
        for message in messages
        if message.get("role") == "assistant"
    ]
    require(
        tokens_student(messages) <= LEGACY_MAX_STUDENT_TOKENS
        and bool(per_turn_tokens)
        and max(per_turn_tokens) <= MAX_ASSISTANT_TOKENS,
        f"{task.task_id}: length F9",
    )
    reasons = oracle_and_read_reasons(task, messages, task.prompt)
    require(not reasons, f"{task.task_id}: shortcut guard {reasons}")
    hygiene = legacy_hygiene_reasons(messages)
    require(not hygiene, f"{task.task_id}: hygiene {hygiene}")
    leak = leak_reasons(task, messages, task.prompt)
    require(not leak, f"{task.task_id}: leakage {leak}")
    check(task, "sft", [
        assistant_message_text(m)
        for m in messages
        if m.get("role") in ("assistant", "tool") and assistant_message_text(m)
    ])
    return True


def minhash_signature(command_sequence, size=5):
    words = normalized_words("\n".join(command_sequence))
    shingles = {" ".join(words[i : i + size]) for i in range(max(0, len(words) - size + 1))}
    return shingles


def jaccard(a, b):
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def dedupe_traces_with_reasons(rows, threshold=0.8):
    """Per-family command 5-shingle Jaccard dedupe; keep the fewer-turn trace.

    Returns ``(kept, duplicates)`` with ``duplicates = [(row, kept_trajectory_id, jaccard)]``.
    """
    kept, duplicates = [], []
    by_family = defaultdict(list)
    for row in sorted(
        rows,
        key=lambda r: (r.get("env_family", ""), r.get("turns", 0), r.get("sha256", "")),
    ):
        calls = tool_calls_from_messages(row.get("messages") or [])
        signature = minhash_signature([call["command"] for call in calls])
        match = None
        for other_sig, other_row in by_family[row.get("env_family", "")]:
            score = jaccard(signature, other_sig)
            if score >= threshold:
                match = (other_row.get("trajectory_id"), round(score, 4))
                break
        if match:
            duplicates.append((row, match[0], match[1]))
            continue
        by_family[row.get("env_family", "")].append((signature, row))
        kept.append(row)
    return kept, duplicates


def dedupe_traces(rows, threshold=0.8):
    """Per-family MinHash over command 5-shingles; keep fewer-turn trace."""
    return dedupe_traces_with_reasons(rows, threshold)[0]


TEACHER_MODES = ("single", "multi")


def teacher_share_report(rows, *, mode="single", min_teachers=2, max_share=0.6):
    counts = Counter(row.get("teacher_model") for row in rows)
    total = sum(counts.values())
    top = max(counts.values()) / total if total else 0.0
    return {
        "mode": mode,
        "teachers": dict(sorted(counts.items())),
        "n_teachers": len(counts),
        "max_share": round(top, 4),
        "min_teachers": min_teachers,
        "max_share_limit": max_share,
        "compliant": bool(total and len(counts) >= min_teachers and top <= max_share),
    }


def apply_dataset_filters(rows, *, teacher_mode="single", min_teachers=2, max_share=0.6, threshold=0.8):
    """Dataset-level F4 (per-family near-duplicate) and F10 (multi-teacher share).

    ``teacher_mode="single"`` records exact F10 compliance in ``distribution_check`` and
    leaves ``filters.F10 = None`` (not enforced, never a silent ``True``).
    ``teacher_mode="multi"`` enforces >= ``min_teachers`` teachers and caps the dominant
    teacher at ``max_share`` (deterministic: lowest per-family rank, then sha256).
    Returns ``(kept, dropped, report)``; dropped rows carry ``reject_reasons``.
    """
    if teacher_mode not in TEACHER_MODES:
        raise ValueError(f"teacher_mode must be one of {TEACHER_MODES}")
    kept, duplicates = dedupe_traces_with_reasons(rows, threshold)
    dropped = []
    for row, partner, score in duplicates:
        row = dict(row, filters=dict(row.get("filters") or {}, F4=False))
        row["reject_reasons"] = list(row.get("reject_reasons") or []) + [f"F4_near_duplicate:{partner}:{score}"]
        dropped.append(row)
    kept_ids = {id(r) for r in kept}
    ordered = [r for r in rows if id(r) in kept_ids]
    survivors = []
    for row in ordered:
        survivors.append(dict(row, filters=dict(row.get("filters") or {}, F4=True)))
    before = teacher_share_report(survivors, mode=teacher_mode, min_teachers=min_teachers, max_share=max_share)
    if teacher_mode == "multi":
        if before["n_teachers"] < min_teachers:
            for row in survivors:
                row["filters"]["F10"] = False
                row["reject_reasons"] = list(row.get("reject_reasons") or []) + [
                    f"F10_too_few_teachers:{before['n_teachers']}<{min_teachers}"
                ]
            dropped.extend(survivors)
            survivors = []
        else:
            counts = Counter(r.get("teacher_model") for r in survivors)
            dominant, dominant_n = counts.most_common(1)[0]
            others = sum(counts.values()) - dominant_n
            cap = math.floor(max_share * others / (1 - max_share)) if max_share < 1 else dominant_n
            if dominant_n > cap:
                rank = Counter()
                ranked = []
                for row in sorted(survivors, key=lambda r: (r.get("env_family", ""), r.get("turns", 0), r.get("sha256", ""))):
                    if row.get("teacher_model") == dominant:
                        ranked.append((rank[row.get("env_family")], row.get("sha256", ""), id(row)))
                        rank[row.get("env_family")] += 1
                keep_ids = {item[2] for item in sorted(ranked)[:cap]}
                next_survivors = []
                for row in survivors:
                    if row.get("teacher_model") == dominant and id(row) not in keep_ids:
                        row["filters"]["F10"] = False
                        row["reject_reasons"] = list(row.get("reject_reasons") or []) + [
                            f"F10_teacher_share_cap:{dominant}"
                        ]
                        dropped.append(row)
                    else:
                        next_survivors.append(row)
                survivors = next_survivors
            for row in survivors:
                row["filters"]["F10"] = True
    after = teacher_share_report(survivors, mode=teacher_mode, min_teachers=min_teachers, max_share=max_share)
    for row in survivors:
        if teacher_mode == "single":
            row["filters"]["F10"] = None
        row["distribution_check"] = {
            k: after[k] for k in ("mode", "n_teachers", "max_share", "compliant")
        }
        row["sha256"] = digest({k: v for k, v in row.items() if k != "sha256"})
    report = {"F4_duplicates": len(duplicates), "F10_before": before, "F10_after": after}
    return survivors, dropped, report


def refilter_row(row, registry, *, tokenizer=None, source=None, line_no=None):
    """Re-run the hardened row-level filters on a stored teacher row (no container needed).

    Sanitizes ``<cwd>`` + control bytes, recomputes ``behavior``/``has_recovery_event``,
    F1-F3/F5-F9/F11-F14 and token lengths. Never mutates ``row``.
    """
    source_sha = row.get("sha256")
    out = {k: v for k, v in row.items() if k not in ("reject_reasons", "failure_class", "sha256")}
    reasons = []
    family = row.get("env_family")
    if family not in registry:
        return dict(out, reject_reasons=[f"unknown_family:{family}"]), None
    task = registry[family].generate(row["seed"], row["tier"])
    if row.get("task_sha256") != digest(task.to_dict()) or row.get("prompt") != task.prompt:
        reasons.append("task_regeneration_mismatch")
    messages = sanitize_messages(row.get("messages") or [])
    analysis = analyze_trace(
        task,
        messages,
        verdict={
            "passed": bool((row.get("verdict") or {}).get("passed", row.get("reward") == 1.0)),
            "reward": float(row.get("reward") or 0.0),
            "integrity_ok": row.get("integrity_ok") is True,
            "preservation_ok": row.get("preservation_ok") is True,
            "unwanted_mutation": bool(row.get("unwanted_mutation", True)),
        },
        termination=row.get("termination"),
        tools=row.get("tools"),
        tokenizer=tokenizer,
    )
    reasons.extend(analysis["reasons"])
    out.update(
        messages=messages,
        behavior=analysis["behavior"],
        has_recovery_event=analysis["has_recovery_event"],
        is_restraint_noop=analysis["is_restraint_noop"],
        assistant_turns=analysis["assistant_turns"],
        turns=analysis["turns"],
        metrics=row_metrics(analysis),
        scope=analysis["scope"],
        filters=analysis["filters"],
        firewall_ok=analysis["filters"]["F7"],
        filter_version=FILTER_VERSION,
        refilter={
            "source": source,
            "source_line": line_no,
            "source_sha256": source_sha,
            "legacy_behavior": row.get("behavior"),
            "legacy_has_recovery_event": row.get("has_recovery_event"),
            "legacy_tokens_student": (row.get("metrics") or {}).get("tokens_student"),
        },
    )
    if reasons:
        out["reject_reasons"] = reasons
    else:
        out["sha256"] = digest({k: v for k, v in out.items() if k != "sha256"})
    return out, (None if reasons else task)


def refilter_rows(rows, registry, *, teacher_mode="single", tokenizer=None, source=None):
    """Deterministic hardened re-filter of stored rows. Returns ``(clean, rejects, report)``."""
    survivors, rejects = [], []
    for line_no, row in enumerate(rows, 1):
        out, task = refilter_row(row, registry, tokenizer=tokenizer, source=source, line_no=line_no)
        (rejects if out.get("reject_reasons") else survivors).append(out)
    clean, dropped, dataset_report = apply_dataset_filters(survivors, teacher_mode=teacher_mode)
    rejects.extend(dropped)
    for row in clean:
        task = registry[row["env_family"]].generate(row["seed"], row["tier"])
        validate_teacher_row(task, row)
    report = refilter_report(rows, clean, rejects, dataset_report)
    return clean, rejects, report


def _filter_of(reason):
    match = re.match(r"^(F\d+)_", str(reason))
    return match.group(1) if match else str(reason).split(":")[0]


def refilter_report(raw_rows, clean, rejects, dataset_report):
    per_filter_any, per_filter_only, reason_kinds = Counter(), Counter(), Counter()
    for row in rejects:
        filters_hit = sorted({_filter_of(r) for r in row.get("reject_reasons", [])}, key=lambda f: (len(f), f))
        for name in filters_hit:
            per_filter_any[name] += 1
        if len(filters_hit) == 1:
            per_filter_only[filters_hit[0]] += 1
        for reason in row.get("reject_reasons", []):
            reason_kinds[":".join(str(reason).split(":")[:1])] += 1
    legacy_recovery = sum(bool(r.get("has_recovery_event")) for r in raw_rows)
    all_recomputed = clean + [r for r in rejects if "behavior" in r]
    return {
        "filter_version": FILTER_VERSION,
        "raw_rows": len(raw_rows),
        "clean_rows": len(clean),
        "rejected_rows": len(rejects),
        "per_filter_rows_failed": dict(sorted(per_filter_any.items(), key=lambda kv: (len(kv[0]), kv[0]))),
        "per_filter_sole_cause": dict(sorted(per_filter_only.items(), key=lambda kv: (len(kv[0]), kv[0]))),
        "reason_kinds": dict(reason_kinds.most_common()),
        "legacy_recovery_rows": legacy_recovery,
        "recomputed_recovery_rows_all": sum(bool(r.get("has_recovery_event")) for r in all_recomputed),
        "recomputed_recovery_rows_clean": sum(bool(r.get("has_recovery_event")) for r in clean),
        "clean_behaviors": dict(sorted(Counter(r.get("behavior") for r in clean).items())),
        "clean_families": dict(sorted(Counter(r.get("env_family") for r in clean).items())),
        "clean_tiers": dict(sorted(Counter(str(r.get("tier")) for r in clean).items())),
        "clean_teachers": dict(sorted(Counter(r.get("teacher_model") for r in clean).items())),
        "dataset": dataset_report,
    }


def load_tokenizer(path):
    if not path:
        return None
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(path), local_files_only=True)


def refilter_file(input_path, output_path, *, rejects_out=None, report_out=None, teacher_mode="single",
                  tokenizer=None, registry=None):
    input_path, output_path = Path(input_path), Path(output_path)
    if input_path.resolve() == output_path.resolve():
        raise ValueError("refusing to overwrite the raw input; choose a different --output")
    raw_rows = list(read(input_path))
    registry = registry or discover_envs()
    source = input_path.name
    clean, rejects, report = refilter_rows(
        raw_rows, registry, teacher_mode=teacher_mode, tokenizer=tokenizer, source=source
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in clean)
    )
    if rejects_out:
        Path(rejects_out).parent.mkdir(parents=True, exist_ok=True)
        Path(rejects_out).write_text(
            "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rejects)
        )
    report.update(
        input=str(input_path),
        input_sha256=hashlib.sha256(input_path.read_bytes()).hexdigest(),
        output=str(output_path),
        output_sha256=hashlib.sha256(output_path.read_bytes()).hexdigest(),
    )
    if report_out:
        Path(report_out).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return clean, rejects, report


def schedule_tasks(
    registry,
    *,
    families=None,
    tasks_per_family=1,
    healthy_per_family=0,
    start=500000,
    tiers=None,
    include_healthy=True,
):
    """Deterministically draw SFT seeds directly from generators.

    ``healthy_per_family`` reserves explicit restraint slots (cycling tiers)
    before filling the remaining repair/task slots from healthy-skipped draws.
    """
    names = sorted(families or registry)
    cursor = start
    tasks = []
    for name in names:
        gen = registry[name]
        per_family = tasks_per_family if isinstance(tasks_per_family, int) else tasks_per_family.get(name, 1)
        per_healthy = (
            healthy_per_family
            if isinstance(healthy_per_family, int)
            else healthy_per_family.get(name, 0)
        )
        chosen_tiers = tiers or list(gen.supported_tiers)
        restraint = []
        for attempt in range(max(64, per_healthy * 128)):
            if len(restraint) >= per_healthy or cursor >= SEEDS["sft"].stop:
                break
            tier = chosen_tiers[len(restraint) % len(chosen_tiers)]
            task = gen.generate(cursor, tier)
            cursor += 1
            if task.metadata.get("expected_answer") is not None:
                continue
            if task.expect_no_mutation:
                restraint.append(task)
        if len(restraint) < per_healthy:
            raise ValueError(f"{name}: unable to schedule {per_healthy} restraint tasks")
        tasks.extend(restraint)
        produced = 0
        for attempt in range(max(64, per_family * 64)):
            if produced >= per_family or cursor >= SEEDS["sft"].stop:
                break
            tier = chosen_tiers[produced % len(chosen_tiers)]
            task = gen.generate(cursor, tier)
            cursor += 1
            if task.metadata.get("expected_answer") is not None:
                continue
            if not include_healthy and task.expect_no_mutation:
                continue
            if per_healthy and task.expect_no_mutation:
                continue
            tasks.append(task)
            produced += 1
        if produced < per_family:
            raise ValueError(f"{name}: unable to schedule {per_family} tasks")
    return tasks


def collect(
    tasks,
    registry,
    *,
    workers=4,
    attempts=1,
    teachers=(DEFAULT_MODEL,),
    thinking="off",
    temperature=0.7,
    extension=DEFAULT_EXTENSION,
    models_json=None,
    auth_json=None,
    pi_bin="pi",
    wall_timeout_s=1800,
    dry_run=False,
    teacher_mode="single",
    tokenizer=None,
):
    jobs = []
    for task in tasks:
        for attempt in range(max(1, attempts)):
            for index, teacher in enumerate(teachers):
                jobs.append((task, teacher, attempt, index))
    results = []

    def work(job):
        task, teacher, attempt, teacher_index = job
        try:
            return run_episode(
                task,
                pool,
                registry,
                teacher_spec=teacher,
                thinking=thinking,
                temperature=temperature,
                attempt=attempt,
                extension=extension,
                models_json=models_json,
                auth_json=auth_json,
                pi_bin=pi_bin,
                wall_timeout_s=wall_timeout_s,
                dry_run=dry_run,
                tokenizer=tokenizer,
            )
        except Exception as error:  # keep collecting; record rejection with traceback class
            return {
                "schema": SCHEMA,
                "task_id": task.task_id,
                "env_family": task.env_family,
                "tier": task.tier,
                "seed": task.seed,
                "teacher_model": teacher,
                "attempt": attempt,
                "accepted": False,
                "reject_reasons": [f"exception:{type(error).__name__}:{str(error)[:300]}"],
                "failure_class": [type(error).__name__],
            }

    with SandboxPool(max_size=max(1, workers)) as pool, ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        for result in executor.map(work, jobs):
            results.append(result)
            status = "ACCEPT" if result.get("filters") and all(
                v is not False for v in result["filters"].values()
            ) else "REJECT"
            reasons = result.get("reject_reasons") or []
            print(
                result.get("task_id"),
                result.get("teacher_model"),
                status,
                result.get("turns"),
                reasons[:2],
                flush=True,
            )
    accepted = []
    rejects = []
    for row in results:
        if row.get("schema") != SCHEMA or "messages" not in row:
            rejects.append(row)
            continue
        ok = all(v is not False for v in row["filters"].values())
        if ok:
            row.pop("reject_reasons", None)
            row.pop("failure_class", None)
            row["sha256"] = digest({k: v for k, v in row.items() if k != "sha256"})
            accepted.append(row)
        else:
            rejects.append(row)
    accepted, dropped, dataset_report = apply_dataset_filters(accepted, teacher_mode=teacher_mode)
    rejects.extend(dropped)
    print(json.dumps({"dataset_filters": dataset_report}, sort_keys=True), flush=True)
    return accepted, rejects


def summary_stats(accepted, rejects):
    reject_reasons = Counter()
    for row in rejects:
        for reason in row.get("reject_reasons", []):
            reject_reasons[str(reason).split(":")[0]] += 1
    families = Counter(row.get("env_family") for row in accepted)
    behaviors = Counter(row.get("behavior") for row in accepted)
    turns = sorted(row.get("turns", 0) for row in accepted)
    return {
        "attempted": len(accepted) + len(rejects),
        "accepted": len(accepted),
        "rejected": len(rejects),
        "accept_rate": round(len(accepted) / max(1, len(accepted) + len(rejects)), 4),
        "families": dict(sorted(families.items())),
        "behaviors": dict(sorted(behaviors.items())),
        "recovery_fraction": round(
            sum(bool(r.get("has_recovery_event")) for r in accepted)
            / max(1, sum(r.get("behavior") != "restraint_no_write" for r in accepted)),
            4,
        ),
        "median_turns": turns[len(turns) // 2] if turns else None,
        "reject_reasons": dict(reject_reasons.most_common()),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teachers", default=DEFAULT_MODEL, help="comma-separated aliases/provider:model")
    parser.add_argument("--provider", default=DEFAULT_PROVIDER)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--tasks-per-family", type=int, default=1)
    parser.add_argument("--healthy-per-family", type=int, default=0)
    parser.add_argument("--start-seed", type=int, default=None)
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--families", help="comma-separated families")
    parser.add_argument("--tiers", help="comma-separated tiers")
    parser.add_argument("--thinking", default="off")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--wall-timeout", type=int, default=1800)
    parser.add_argument("--extension", type=Path, default=DEFAULT_EXTENSION)
    parser.add_argument("--models-json", type=Path)
    parser.add_argument("--auth-json", type=Path)
    parser.add_argument("--pi-bin", default="pi")
    parser.add_argument("--output", type=Path, default=DATA / TEACHER_FILE)
    parser.add_argument("--rejects-out", type=Path, default=None)
    parser.add_argument("--extend", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json-report", type=Path)
    parser.add_argument(
        "--refilter", type=Path, metavar="INPUT",
        help="re-run the hardened filters on an existing teacher JSONL (never modified) and write --output",
    )
    parser.add_argument(
        "--teacher-mode", choices=TEACHER_MODES, default="single",
        help="F10: 'single' logs exact teacher-share compliance; 'multi' enforces >=2 teachers, <=60%% each",
    )
    parser.add_argument("--tokenizer", type=Path, help="student tokenizer dir for exact F9 lengths")
    args = parser.parse_args(argv)
    tokenizer = load_tokenizer(args.tokenizer)
    if args.refilter:
        if args.output == DATA / TEACHER_FILE:
            parser.error("--refilter requires an explicit --output (raw teacher file is immutable)")
        clean, rejects, report = refilter_file(
            args.refilter,
            args.output,
            rejects_out=args.rejects_out,
            report_out=args.json_report,
            teacher_mode=args.teacher_mode,
            tokenizer=tokenizer,
        )
        print(json.dumps(report, sort_keys=True))
        return 0

    teachers = []
    for item in args.teachers.split(","):
        item = item.strip()
        if not item:
            continue
        teachers.append(item)
    registry = discover_envs()
    families = args.families.split(",") if args.families else None
    tiers = [int(t) for t in args.tiers.split(",")] if args.tiers else None
    existing_rows = []
    if args.extend and args.output.exists():
        existing_rows = list(read(args.output))
    start_seed = args.start_seed
    if start_seed is None:
        start_seed = max((r.get("seed", 500000) for r in existing_rows), default=499999) + 1
    tasks_for_run = schedule_tasks(
        registry,
        families=families,
        tasks_per_family=max(0, args.tasks_per_family),
        healthy_per_family=max(0, args.healthy_per_family),
        tiers=tiers,
        start=start_seed,
    )
    if not args.dry_run and not args.extension.exists():
        parser.error(f"bash extension missing: {args.extension}")
    accepted_new, rejects = collect(
        tasks_for_run,
        registry,
        workers=max(1, args.workers),
        attempts=max(1, args.attempts),
        teachers=teachers or [args.model],
        thinking=args.thinking,
        temperature=args.temperature,
        extension=args.extension,
        models_json=args.models_json,
        auth_json=args.auth_json,
        pi_bin=args.pi_bin,
        wall_timeout_s=max(30, args.wall_timeout),
        dry_run=args.dry_run,
        teacher_mode=args.teacher_mode,
        tokenizer=tokenizer,
    )
    accepted = []
    if args.extend and args.output.exists():
        accepted = list(existing_rows)
        seen_task_ids = {(r.get("env_family"), r.get("seed"), r.get("task_id")) for r in accepted}
        seen_seeds = {r.get("seed") for r in accepted}
        accepted_new = [
            r for r in accepted_new
            if r.get("seed") not in seen_seeds
            and (r.get("env_family"), r.get("seed"), r.get("task_id")) not in seen_task_ids
        ]
    accepted.extend(accepted_new)
    accepted = dedupe_traces(accepted)
    for row in accepted:
        # Full re-validation against generator and firewall before publish.
        task = registry[row["env_family"]].generate(row["seed"], row["tier"])
        validate_teacher_row(task, row)
    if accepted:
        write(args.output.name if args.output.parent == DATA else args.output.name, accepted) if args.output.parent == DATA else (
            args.output.write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in accepted))
        )
    elif args.output.exists():
        args.output.write_text("")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text("")
    if args.rejects_out:
        args.rejects_out.parent.mkdir(parents=True, exist_ok=True)
        args.rejects_out.write_text(
            "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rejects)
        )
    report = summary_stats(accepted_new, rejects)
    report.update(output=str(args.output), accepted_total=len(accepted))
    print(json.dumps(report, sort_keys=True))
    if args.json_report:
        args.json_report.write_text(json.dumps(report, indent=2, sort_keys=True))
    return 0 if accepted or args.dry_run else 1


if __name__ == "__main__":
    raise SystemExit(main())
