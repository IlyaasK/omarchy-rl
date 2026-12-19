"""Offline gate. Rebuild explicitly via python -m core.build_manifest, then review and pin."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import struct
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .types import TaskInstance

MANIFEST = Path(__file__).with_name("eval_exclusion_manifest.json")
PIN = "2dc1d1cfa1792ebdef6b788e8482355bb700602edf547eab674d3dbf9aa7b4a0"

# Bounded, disjoint seed namespaces. Public release seeds are 800_100..810_000.
SEED_NAMESPACES = {
    "val": (10_000, 100_000),
    "train": (100_000, 500_000),
    "sft": (500_000, 600_000),
    "anchor": (600_000, 700_000),
    "release": (800_000, 900_000),
}
PUBLIC_FIXTURE_KEYS = {
    "params",
    "root",
    "protected",
    "blocks",
    "split",
    "editable",
    "mutable",
    "allowed_mutations",
    "allowed_prefixes",
    "target_files",
    "fixtures",
    "family",
    "category",
    "tier",
    "expect_no_mutation",
    "omarchy_anchor",
}


def seed_in_split(seed, split):
    return (
        split in SEED_NAMESPACES
        and type(seed) is int
        and SEED_NAMESPACES[split][0] <= seed < SEED_NAMESPACES[split][1]
    )


def infer_split(seed):
    return next(
        (k for k, (lo, hi) in SEED_NAMESPACES.items() if type(seed) is int and lo <= seed < hi),
        "train",
    )


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


@lru_cache(maxsize=65536)
def _gram_digest(text: str) -> bytes:
    return hashlib.sha256(text.encode()).digest()[:8]


def grams(text):
    text = normalize(text)
    for seq, sep in ((text, ""), (re.findall(r"\w+", text), " ")):
        yield {_gram_digest(sep.join(seq[i : i + 8])) for i in range(len(seq) - 7)}


def pack(text):
    return [base64.b64encode(b"".join(sorted(g))).decode() for g in grams(text)]


@lru_cache(maxsize=1)
def _load():
    raw = MANIFEST.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("untrusted exclusion manifest")
    data = json.loads(raw)
    prompts = data["prompts"]
    if not prompts or not data["tasks"]:
        raise ValueError("empty exclusion manifest")
    for key, pair in prompts.items():
        prompts[key] = tuple(
            frozenset(v for (v,) in struct.iter_unpack("8s", base64.b64decode(g, validate=True)))
            for g in pair
        )
    ids = set(data["tasks"]) | set(data["aliases"])
    markers = set(data["forbidden"]) | {
        s for s in ids if "-" in s or s.startswith("work.") or re.fullmatch(r"[a-f0-9]{12,}", s)
    }
    # Numeric aliases are PR/issue numbers; match only in explicit PR/issue/# context.
    numeric_ids = sorted((s for s in ids if s.isdigit()), key=len, reverse=True)
    numeric_context = (
        re.compile(
            r"\b(?:pr|pull\s+request|issue|#)\s*#?\s*("
            + "|".join(map(re.escape, numeric_ids))
            + r")\b",
            re.I,
        )
        if numeric_ids
        else None
    )
    return (
        data,
        {s.casefold() for s in ids},
        re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(markers))) + r")(?!\w)", re.I),
        numeric_context,
    )


@lru_cache(maxsize=1)
def _marker_parts():
    data, *_ = _load()
    base_ids = set(data["tasks"]) | set(data["aliases"])
    marker_set = set(data["forbidden"]) | {
        s
        for s in base_ids
        if "-" in s or s.startswith("work.") or re.fullmatch(r"[a-f0-9]{12,}", s)
    }
    inside = frozenset(s.casefold() for s in marker_set if re.fullmatch(r"[\w.-]+", s))
    other = sorted(
        (s for s in marker_set if not re.fullmatch(r"[\w.-]+", s)), key=len, reverse=True
    )
    return inside, (
        re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, other)) + r")(?!\w)", re.I)
        if other
        else None
    )


_RUN_RE = re.compile(r"[\w.-]+")


def _marker_hit(text, inside, other_re):
    for m in _RUN_RE.finditer(text):
        run, n = m.group(0), len(m.group(0))
        if not n:
            continue
        starts = [0] + [i for i in range(1, n) if run[i] in "-."]
        ends = [n] + [i for i in range(1, n) if run[i - 1] in "-."]
        if any(run[i:j] in inside for i in starts for j in ends if j > i):
            return True
    return bool(other_re is not None and other_re.search(text))


def _build_ngram_index(prompts):
    index, lengths = ({}, {}), {}
    for key, pair in prompts.items():
        for side, s in enumerate(pair):
            lengths[key, side] = len(s)
            for gram in s:
                index[side].setdefault(gram, []).append(key)
    return index, lengths


@lru_cache(maxsize=1)
def _ngram_index():
    return _build_ngram_index(_load()[0]["prompts"])


try:
    import numpy as _np
except Exception:
    _np = None


def _build_numpy_index(prompts):
    keys = list(prompts)
    n = len(keys)
    docs = ({}, {})
    lens = (_np.zeros(n, dtype=_np.int32), _np.zeros(n, dtype=_np.int32))
    for i, key in enumerate(keys):
        for side, s in enumerate(prompts[key]):
            lens[side][i] = len(s)
            for gram in s:
                docs[side].setdefault(gram, []).append(i)
    return tuple(
        ({g: _np.asarray(v, dtype=_np.int32) for g, v in docs[s].items()}, lens[s]) for s in (0, 1)
    ), n


@lru_cache(maxsize=1)
def _numpy_ngram_index():
    return _build_numpy_index(_load()[0]["prompts"])


def _numpy_ngram_score(prompts, candidate):
    packed, n = _numpy_ngram_index()
    if n != len(prompts):
        packed, n = _build_numpy_index(prompts)
    best = 0.0
    for side, cand in enumerate(candidate):
        if not cand:
            continue
        docs, lens = packed[side]
        arrays = [docs[g] for g in cand if g in docs]
        if not arrays:
            continue
        counts = _np.bincount(_np.concatenate(arrays), minlength=n).astype(_np.float64)
        mask = (counts > 0) & (lens > 0)
        if not mask.any():
            continue
        overlap = counts[mask] / (len(cand) + lens[mask].astype(_np.float64) - counts[mask])
        best = max(best, float(overlap.max()))
    return best


@dataclass(frozen=True)
class FirewallReport:
    passed: bool
    reasons: tuple[str, ...]
    max_jaccard: float

    @property
    def ok(self):
        return self.passed


def _leaks(value, visible, key="", public=False):
    # Paths and fixture inputs are public. A structured answer must not appear
    # as a whole, even though its individual fields may be observable evidence.
    if value is None or value == "" or value == {} or value == []:
        return False
    if isinstance(value, (dict, list, tuple)):
        compact = re.sub(r"\s+", "", visible)
        if (not public or key == "params") and any(
            normalize(json.dumps(value, sort_keys=sort)).replace(" ", "") in compact
            for sort in (False, True)
        ):
            return True
        if key == "expected_answer" and isinstance(value, dict) and len(value) > 1:
            return any(
                isinstance(v, (dict, list, tuple)) and _leaks(v, visible, "expected_answer", False)
                for v in value.values()
            )
        if isinstance(value, dict):
            for k, v in value.items():
                fixture = public or k in PUBLIC_FIXTURE_KEYS
                if re.search(
                    r"answer|secret|expected|verifier|assertion|hidden|solution|oracle|private|gold",
                    k,
                    re.I,
                ):
                    fixture = False
                if _leaks(v, visible, k, fixture):
                    return True
            return False
        return any(_leaks(v, visible, key, public) for v in value)
    return not public and bool(
        re.search(r"(?<!\w)" + re.escape(normalize(str(value))) + r"(?!\w)", visible)
    )


class ContaminationFirewall:
    def __init__(self, split="train", threshold=0.35):
        if split not in SEED_NAMESPACES or not 0 < threshold <= 1:
            raise ValueError("invalid split or threshold")
        self.split, self.threshold = split, threshold
        self.data, self.ids, self.markers, self.numeric_context = _load()
        self.marker_inside, self.marker_other = _marker_parts()

    def check_instance(self, instance: TaskInstance) -> FirewallReport:
        reasons = []
        seed = instance.seed
        if not seed_in_split(seed, self.split):
            reasons.append("seed_namespace")
        if instance.metadata.get("split", self.split) != self.split:
            reasons.append("split_mismatch")
        prompt = instance.prompt
        if not prompt.strip():
            reasons.append("empty_prompt")
        if len(normalize(prompt)) < 8:
            reasons.append("short_prompt")
        digest = sha(prompt)
        if digest in self.data["prompts"] or digest in self.data["extra_prompt_hashes"]:
            reasons.append("exact_prompt")
        candidate = tuple(grams(prompt))
        score = 0.0
        if _np is not None:
            score = _numpy_ngram_score(self.data["prompts"], candidate)
        else:
            index, lengths = _ngram_index()
            if lengths and len(lengths) != 2 * len(self.data["prompts"]):
                index, lengths = _build_ngram_index(self.data["prompts"])
            for side, cand in enumerate(candidate):
                if not cand:
                    continue
                counts = {}
                for gram in cand:
                    for key in index[side].get(gram, ()):
                        counts[key, side] = counts.get((key, side), 0) + 1
                for (key, s), common in counts.items():
                    if s == side and lengths.get((key, side), 0):
                        score = max(score, common / (len(cand) + lengths[key, side] - common))
        if score >= self.threshold:
            reasons.append("ngram_overlap")
        visible = normalize(
            "\n".join(
                [
                    prompt,
                    instance.setup_script or "",
                    *instance.setup_files,
                    *instance.setup_files.values(),
                ]
            )
        )
        visible_prompt = normalize("\n".join([prompt, instance.setup_script or ""]))
        visible_files = normalize(
            "\n".join([prompt, *instance.setup_files, *instance.setup_files.values()])
        )
        identity = normalize(f"{instance.task_id} {instance.env_family}")
        declared = set()

        def nums(v):
            if isinstance(v, bool):
                return
            if isinstance(v, int):
                declared.add(str(v))
            elif isinstance(v, str):
                declared.update(re.findall(r"\b\d+\b", v))
            elif isinstance(v, dict):
                [nums(x) for x in v.values()]
            elif isinstance(v, (list, tuple, set)):
                [nums(x) for x in v]

        nums(instance.metadata.get("params"))
        numeric_hit = bool(
            self.numeric_context
            and any(
                normalize(m.group(1)) in self.ids and normalize(m.group(1)) not in declared
                for m in self.numeric_context.finditer(visible_prompt)
            )
        )
        if (
            self.ids.intersection(re.split(r"[:\s]", identity))
            or _marker_hit(identity, self.marker_inside, self.marker_other)
            or _marker_hit(visible, self.marker_inside, self.marker_other)
            or numeric_hit
        ):
            reasons.append("evaluation_identifier")
        if any(
            token in self.data["commits"]
            for token in re.findall(
                r"\b[a-f0-9]{40}\b", visible + " " + json.dumps(instance.metadata).lower()
            )
        ):
            reasons.append("evaluation_commit")
        # A repair can consist of deleting one line in the target. An
        # unchanged companion file isn't a solution to a multi-file repair.
        refs = instance.reference_files
        if (
            _leaks(instance.metadata, visible)
            or (
                instance.reference_script.strip()
                and normalize(instance.reference_script) in visible_files
            )
            or (refs and all(instance.setup_files.get(k) == v for k, v in refs.items()))
            or any(
                normalize(v) in normalize(prompt)
                or any(
                    normalize(v) in normalize(text)
                    for path, text in instance.setup_files.items()
                    if path != k
                )
                for k, v in refs.items()
                if v.strip() and instance.setup_files.get(k) != v
            )
        ):
            reasons.append("verifier_leak")
        return FirewallReport(not reasons, tuple(reasons), score)


@lru_cache(maxsize=8)
def _gate_for_split(split):
    return ContaminationFirewall(split)


def enforce_task_firewall(task: TaskInstance) -> TaskInstance:
    """Self-enforce the firewall from every generator (all 50 families)."""
    split = task.metadata.get("split")
    if split == "invalid":
        return task
    if split not in SEED_NAMESPACES:
        split = infer_split(task.seed)
    if getattr(task, "_firewall_checked", None) == split:
        return task
    report = _gate_for_split(split).check_instance(task)
    if report.reasons == ("seed_namespace",):
        task.metadata["split"] = "invalid"
        return task
    if not report.passed:
        raise ValueError((task.task_id, report.reasons))
    task.metadata.setdefault("split", split)
    try:
        object.__setattr__(task, "_firewall_checked", split)
    except AttributeError:
        pass
    return task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan-dir", type=Path, required=True)
    parser.add_argument("--split", choices=tuple(SEED_NAMESPACES), default="train")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    gate = ContaminationFirewall(args.split)
    start = args.seed if args.seed is not None else SEED_NAMESPACES[args.split][0]
    root = args.scan_dir.resolve(strict=True)

    def instances():
        from .registry import discover_envs

        if root.is_dir() and any(root.rglob("*.py")):
            for gen in discover_envs(root).values():
                for tier in gen.supported_tiers:
                    for seed in range(start, start + args.count):
                        yield gen.generate(seed, tier)
            return
        paths = [root] if root.is_file() else sorted(root.rglob("*.json*"))
        required_keys = {"env_family", "seed", "tier", "task_id", "prompt"}
        for path in paths:
            if path.suffix not in (".json", ".jsonl"):
                continue
            with path.open() as f:
                rows = (
                    (json.loads(s) for s in f if s.strip())
                    if path.suffix == ".jsonl"
                    else json.load(f)
                )
            for row in [rows] if isinstance(rows, dict) else rows:
                if root.is_dir() and (not isinstance(row, dict) or not required_keys.issubset(row)):
                    continue
                yield TaskInstance(**row)

    total = failed = 0
    for instance in instances():
        total += 1
        report = gate.check_instance(instance)
        if not report.passed:
            failed += 1
            print(json.dumps({"task_id": instance.task_id, "reasons": report.reasons}))
    print(json.dumps({"scanned": total, "failed": failed, "split": args.split}))
    return int(not total or bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
