"""Nibbling-style episode cost: C(e) = T_out + 0.2*T_new_in + 50.0*t_tool + w_turn*N_turns."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

INPUT_TOKEN_WEIGHT = 0.2
TOOL_SECOND_WEIGHT = 50.0
DEFAULT_TURN_WEIGHT = 1.0
HACK_REWARD = -1.0
_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def estimate_tokens(text: str | None) -> int:
    if not text:
        return 0
    return max(math.ceil(len(text) / 4), len(_TOKEN_RE.findall(text)))


def _json_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        return str(value)


def _get(message: Any):
    return message.get if isinstance(message, dict) else lambda k, d=None: getattr(message, k, d)


def _role(message: Any):
    return message.get("role") if isinstance(message, dict) else getattr(message, "role", None)


def message_output_tokens(message: dict[str, Any] | Any) -> int:
    get = _get(message)
    parts = [_json_text(get(k, "")) for k in ("content", "reasoning_content", "reasoning")]
    parts.append(_json_text(get("tool_calls", [])))
    return estimate_tokens("\n".join(p for p in parts if p))


def message_input_tokens(message: dict[str, Any] | Any) -> int:
    return estimate_tokens(_json_text(_get(message)("content", "")))


def action_tokens_from_messages(messages: Iterable[dict[str, Any] | Any]) -> int:
    return sum(message_output_tokens(m) for m in messages if _role(m) == "assistant")


def new_input_tokens_from_messages(messages: Iterable[dict[str, Any] | Any]) -> int:
    return sum(
        message_input_tokens(m) for m in messages if _role(m) in ("user", "tool", "function")
    )


def compute_cost(
    output_tokens=None,
    new_input_tokens=None,
    tool_time_s=None,
    turns=None,
    *,
    T_out=None,
    T_new_in=None,
    t_tool=None,
    N_turns=None,
    input_token_weight=INPUT_TOKEN_WEIGHT,
    tool_second_weight=TOOL_SECOND_WEIGHT,
    turn_weight=DEFAULT_TURN_WEIGHT,
) -> float:
    def pick(a: Any, b: Any) -> float:
        v = a if a is not None else b
        return 0.0 if v is None else float(v)

    out = max(0.0, pick(output_tokens, T_out))
    inp = max(0.0, pick(new_input_tokens, T_new_in))
    tool = max(0.0, pick(tool_time_s, t_tool))
    n_turns = max(0.0, pick(turns, N_turns))
    return (
        out
        + float(input_token_weight) * inp
        + float(tool_second_weight) * tool
        + float(turn_weight) * n_turns
    )


episode_cost = compute_cost
nibbling_cost = compute_cost


def cost_from_messages(
    messages, *, tool_time_s: float = 0.0, turns=None, turn_weight: float = DEFAULT_TURN_WEIGHT
) -> float:
    msgs = list(messages)
    if turns is None:
        turns = sum(1 for m in msgs if _role(m) == "assistant")
    return compute_cost(
        action_tokens_from_messages(msgs),
        new_input_tokens_from_messages(msgs),
        tool_time_s,
        turns,
        turn_weight=turn_weight,
    )


@dataclass
class EfficiencyTracker:
    output_tokens: int = 0
    new_input_tokens: int = 0
    tool_time_s: float = 0.0
    turns: int = 0
    reasoning_tokens: int = 0
    assistant_text_tokens: int = 0
    tool_call_tokens: int = 0
    tool_output_chars: int = 0
    _turn_weight: float = DEFAULT_TURN_WEIGHT
    history: list[dict[str, Any]] = field(default_factory=list)

    def record_turn(
        self,
        assistant_text=None,
        tool_calls=None,
        observations=None,
        *,
        reasoning=None,
        tool_time_s: float = 0.0,
    ) -> float:
        calls = list(tool_calls or [])
        text_tokens = estimate_tokens(assistant_text or "")
        reasoning_tokens = estimate_tokens(reasoning or "")
        call_tokens = estimate_tokens(_json_text(calls))
        observations = list(observations or [])
        obs_chars = sum(len(str(o)) for o in observations)
        obs_tokens = sum(estimate_tokens(str(o)) for o in observations)
        turn_out = text_tokens + reasoning_tokens + call_tokens
        self.turns += 1
        self.output_tokens += turn_out
        self.reasoning_tokens += reasoning_tokens
        self.assistant_text_tokens += text_tokens
        self.tool_call_tokens += call_tokens
        self.new_input_tokens += obs_tokens
        self.tool_time_s += max(0.0, float(tool_time_s))
        self.tool_output_chars += obs_chars
        self.history.append(
            {
                "turn": self.turns,
                "output_tokens": turn_out,
                "reasoning_tokens": reasoning_tokens,
                "assistant_text_tokens": text_tokens,
                "tool_call_tokens": call_tokens,
                "new_input_tokens": obs_tokens,
                "tool_output_chars": obs_chars,
                "tool_time_s": float(tool_time_s),
            }
        )
        return self.cost()

    def cost(self, turn_weight=None) -> float:
        weight = self._turn_weight if turn_weight is None else float(turn_weight)
        return compute_cost(
            self.output_tokens,
            self.new_input_tokens,
            self.tool_time_s,
            self.turns,
            turn_weight=weight,
        )

    def summary(self, turn_weight=None) -> dict[str, Any]:
        weight = self._turn_weight if turn_weight is None else float(turn_weight)
        return {
            "turns": self.turns,
            "output_tokens": self.output_tokens,
            "action_tokens": self.output_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "assistant_text_tokens": self.assistant_text_tokens,
            "tool_call_tokens": self.tool_call_tokens,
            "new_input_tokens": self.new_input_tokens,
            "tool_time_s": round(self.tool_time_s, 6),
            "tool_output_chars": self.tool_output_chars,
            "turn_weight": weight,
            "cost": round(self.cost(weight), 6),
        }


def nibbling_hinge_reward(
    *, passed, hack_detected, cost, budget_c=None, cap_c=None, budget_cap=None, cap=None
) -> float:
    if hack_detected:
        return HACK_REWARD
    if not passed:
        return 0.0
    b = budget_c if budget_c is not None else budget_cap
    c = cap_c if cap_c is not None else cap
    if b is None or c is None:
        raise ValueError("nibbling_hinge requires budget_c and cap_c")
    b, c, cost = float(b), float(c), float(cost)
    if cost <= b:
        return 1.0
    if cost >= c or c <= b:
        return 0.0
    return max(0.0, min(1.0, (c - cost) / (c - b)))


def affine_reward(*, passed, hack_detected, cost, lambda_c=0.0, lambda_cost=None) -> float:
    if hack_detected:
        return HACK_REWARD
    if not passed:
        return 0.0
    lam = float(lambda_c if lambda_cost is None else lambda_cost)
    return max(0.0, min(1.0, 1.0 - lam * float(cost)))


def skittle_ratchet_reward(passed, cost_c, budget_b, hack_detected=False, pass_floor=0.50) -> float:
    if hack_detected:
        return HACK_REWARD
    if not passed:
        return 0.0
    b, c, floor = float(budget_b), float(cost_c), float(pass_floor)
    if not math.isfinite(b) or b <= 0.0:
        raise ValueError("budget_b must be finite and > 0")
    if not math.isfinite(c) or c < 0.0:
        raise ValueError("cost_c must be finite and >= 0")
    if not (0.0 <= floor < 1.0):
        raise ValueError("pass_floor must be in [0, 1)")
    value = floor + (1.0 - floor) * math.exp(-max(0.0, c) / b)
    if value <= floor:
        value = math.nextafter(floor, math.inf)  # exp underflow preserves floor
    return min(1.0, value)


def _median(values):
    vals = sorted(float(v) for v in values)
    if not vals:
        raise ValueError("median of empty sequence")
    mid = len(vals) // 2
    return vals[mid] if len(vals) % 2 else 0.5 * (vals[mid - 1] + vals[mid])


class CostRatchet:
    VERSION = 1

    def __init__(
        self,
        initial_budgets=None,
        *,
        repair_default=2500.0,
        healthy_default=2000.0,
        floor_ratio=0.50,
        abs_floor=400.0,
        decay=0.80,
    ) -> None:
        if not (0.0 < floor_ratio <= 1.0):
            raise ValueError("floor_ratio must be in (0, 1]")
        if abs_floor <= 0.0:
            raise ValueError("abs_floor must be > 0")
        if not (0.0 <= decay < 1.0):
            raise ValueError("decay must be in [0, 1)")
        self.repair_default, self.healthy_default = float(repair_default), float(healthy_default)
        self.floor_ratio, self.abs_floor, self.decay = (
            float(floor_ratio),
            float(abs_floor),
            float(decay),
        )
        self._entries: dict[str, dict[str, Any]] = {}
        for key, b0 in (initial_budgets or {}).items():
            self.set_initial(key, b0, force=True)

    @staticmethod
    def normalize_key(key):
        if not isinstance(key, tuple):
            return str(key)
        family, healthy = key[0], bool(key[1])
        return f"{family}:{'healthy' if healthy else 'repair'}"

    def _default_for(self, key):
        return self.healthy_default if key.endswith(":healthy") else self.repair_default

    def _floor_for(self, b0):
        return min(b0, max(self.floor_ratio * b0, min(self.abs_floor, b0)))

    @staticmethod
    def _entry(b0):
        return {
            "initial": b0,
            "budget": b0,
            "updates": 0,
            "last_q": None,
            "last_pass_rate": None,
            "last_costs_n": 0,
        }

    def _ensure(self, key):
        k = self.normalize_key(key)
        if k in self._entries:
            return self._entries[k]
        b0 = float(self._default_for(k))
        if not math.isfinite(b0) or b0 <= 0.0:
            raise ValueError("initial budget must be finite and > 0")
        self._entries[k] = self._entry(b0)
        return self._entries[k]

    def initial(self, key):
        return float(self._ensure(key)["initial"])

    def budget(self, key):
        return float(self._ensure(key)["budget"])

    def floor(self, key):
        return self._floor_for(self.initial(key))

    def set_initial(self, key, b0, *, force=False):
        k = self.normalize_key(key)
        val = float(b0)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError("initial budget must be finite and > 0")
        if k in self._entries and not force:
            return float(self._entries[k]["budget"])
        self._entries[k] = self._entry(val)
        return val

    def update(self, key, passing_costs, pass_rate):
        # Tighten: max(floor(B_0), 0.80 * B_cur + 0.20 * q), floor <= 0.50*B_0 and 400.0
        entry = self._ensure(key)
        b0, cur, pr = float(entry["initial"]), float(entry["budget"]), float(pass_rate)
        costs = [
            float(c)
            for c in passing_costs
            if c is not None and math.isfinite(float(c)) and float(c) >= 0.0
        ]
        entry["last_pass_rate"] = pr
        entry["last_costs_n"] = len(costs)
        if pr < 0.33 or not costs:
            return cur
        q = _median(costs)
        entry["last_q"] = q
        if q < cur:
            nxt = max(self._floor_for(b0), self.decay * cur + (1.0 - self.decay) * q)
            nxt = min(b0, max(0.0, nxt))
            if nxt < cur:
                entry["budget"] = cur = nxt
                entry["updates"] = int(entry.get("updates", 0)) + 1
        return cur

    def to_dict(self) -> dict[str, Any]:
        config = {
            "repair_default": self.repair_default,
            "healthy_default": self.healthy_default,
            "floor_ratio": self.floor_ratio,
            "abs_floor": self.abs_floor,
            "decay": self.decay,
        }
        return {
            "version": self.VERSION,
            "config": config,
            "entries": {k: dict(v) for k, v in sorted(self._entries.items())},
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CostRatchet":
        cfg = payload.get("config") or {}
        obj = cls(
            repair_default=float(cfg.get("repair_default", 2500.0)),
            healthy_default=float(cfg.get("healthy_default", 2000.0)),
            floor_ratio=float(cfg.get("floor_ratio", 0.50)),
            abs_floor=float(cfg.get("abs_floor", 400.0)),
            decay=float(cfg.get("decay", 0.80)),
        )
        for key, entry in (payload.get("entries") or {}).items():
            k = obj.normalize_key(key)
            b0 = float(entry.get("initial", obj._default_for(k)))
            if not math.isfinite(b0) or b0 <= 0.0:
                raise ValueError("invalid ratchet initial budget")
            budget = min(b0, max(obj._floor_for(b0), float(entry.get("budget", b0))))
            obj._entries[k] = {
                "initial": b0,
                "budget": budget,
                "updates": int(entry.get("updates", 0)),
                "last_q": entry.get("last_q"),
                "last_pass_rate": entry.get("last_pass_rate"),
                "last_costs_n": int(entry.get("last_costs_n", 0)),
            }
        return obj

    def save(self, path) -> None:
        from pathlib import Path

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path) -> "CostRatchet":
        from pathlib import Path

        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def shape_reward(
    *,
    passed,
    hack_detected,
    cost,
    mode="nibbling_hinge",
    budget_c=None,
    budget_b=None,
    cap_c=None,
    lambda_c=0.0,
    pass_floor=0.50,
    binary=False,
) -> float:
    if hack_detected:
        return HACK_REWARD
    if not passed:
        return 0.0
    if binary or mode in ("binary", "strict_binary", None, "none"):
        return 1.0
    if mode in ("skittle_ratchet", "skittle", "ratchet"):
        b = budget_b if budget_b is not None else budget_c
        if b is None:
            raise ValueError("skittle_ratchet mode requires budget_b or budget_c")
        return skittle_ratchet_reward(
            passed=passed,
            cost_c=cost,
            budget_b=b,
            hack_detected=hack_detected,
            pass_floor=pass_floor,
        )
    if mode in ("nibbling_hinge", "nibbling", "hinge"):
        return nibbling_hinge_reward(
            passed=passed, hack_detected=hack_detected, cost=cost, budget_c=budget_c, cap_c=cap_c
        )
    if mode in ("affine", "swe2", "cognition"):
        return affine_reward(
            passed=passed, hack_detected=hack_detected, cost=cost, lambda_c=lambda_c
        )
    raise ValueError(f"unknown efficiency reward mode: {mode}")


def compact_tool_output(
    output: str, max_chars: int = 4000, *, head_ratio: float = 0.5, line_range_hint: bool = True
) -> str:
    if output is None:
        return ""
    text = str(output)
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    if max_chars < 80:
        return text[:max_chars]
    lines = text.splitlines(keepends=True)
    if len(lines) <= 2:
        marker = f"\n... [compact: {len(text) - max_chars + 1} chars omitted] ...\n"
        budget = max_chars - len(marker)
        if budget < 2:
            return text[:max_chars]
        head = int(budget * max(0.1, min(0.9, head_ratio)))
        tail = budget - head
        return text[:head] + marker + (text[-tail:] if tail else "")
    marker_budget = min(120, max_chars // 4)
    keep = max_chars - marker_budget
    head_limit = int(keep * max(0.1, min(0.9, head_ratio)))
    head_parts, used = [], 0
    for line in lines:
        if used + len(line) > head_limit and head_parts:
            break
        head_parts.append(line)
        used += len(line)
        if used >= head_limit:
            break
    head_count, tail_limit = len(head_parts), keep - used
    tail_lines, used_tail = [], 0
    for line in reversed(lines[head_count:]):
        if used_tail + len(line) > tail_limit and tail_lines:
            break
        tail_lines.append(line)
        used_tail += len(line)
        if used_tail >= tail_limit:
            break
    tail_lines.reverse()
    omitted_start, omitted_end = head_count + 1, len(lines) - len(tail_lines)
    if line_range_hint and omitted_end >= omitted_start:
        marker = (
            f"\n... [compact: omitted lines {omitted_start}-{omitted_end} "
            f"({omitted_end - omitted_start + 1} lines)] ...\n"
        )
    else:
        marker = "\n... [compact output] ...\n"
    result = "".join(head_parts) + marker + "".join(tail_lines)
    if len(result) > max_chars:
        result = result[: max_chars - 20].rstrip() + "\n... [compact]\n"
    return result[:max_chars]
