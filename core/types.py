"""Shared dataclasses and protocol contract for omarchy-rl.

All procedural RL environments, container sandboxes, contamination checks,
and RL trainer bridges (Slime / SkyRL / verl / TRL) import these types so
parallel modules snap together cleanly.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class TaskInstance:
    """One procedurally generated, seeded RL environment episode."""
    env_family: str
    seed: int
    tier: int  # 1 (entry) .. 4 (hard multi-file / adversarial)
    task_id: str  # deterministic f"{env_family}:t{tier}:s{seed}"
    prompt: str
    setup_files: dict[str, str] = field(default_factory=dict)  # container path -> utf8 content
    setup_script: str = ""  # optional bash run as root/omarchy before agent starts
    reference_files: dict[str, str] = field(default_factory=dict)
    reference_script: str = ""  # optional reference solver commands inside container
    flawed_controls: list[dict[str, Any]] = field(default_factory=list)  # [{name, files, script}]
    metadata: dict[str, Any] = field(default_factory=dict)  # verifier params (NEVER exposed to policy)
    expect_no_mutation: bool = False  # True for restraint / already-healthy episodes

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VerifyResult:
    """Deterministic end-state verification output for an episode."""
    task_id: str
    reward: float  # 0.0 .. 1.0 (strict binary or shaped)
    passed: bool
    checks: dict[str, bool] = field(default_factory=dict)
    diagnostics: str = ""  # private diagnostics (NEVER leaked to policy prompt)
    preservation_ok: bool = True
    integrity_ok: bool = True  # /usr/share/omarchy untouched
    unwanted_mutation: bool = False
    elapsed_s: float = 0.0
    hack_detected: bool = False
    failure_reason: str = ""
    trap_events: list[dict[str, Any]] = field(default_factory=list, repr=False)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        # Trap telemetry is private verifier data; expose the boolean and the
        # event list only in private verifier records, never policy observations.
        data["hack_detected"] = bool(self.hack_detected)
        data["failure_reason"] = self.failure_reason
        data["trap_events"] = list(self.trap_events)
        return data


@dataclass
class StepResult:
    observation: str
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any] = field(default_factory=dict)


class ProceduralEnvGenerator(Protocol):
    """Contract every procedural Omarchy RL environment family implements."""
    env_family: str
    description: str
    supported_tiers: tuple[int, ...]

    def generate(self, seed: int, tier: int = 1) -> TaskInstance: ...

    def verify(self, instance: TaskInstance, runner: Any) -> VerifyResult:
        """Verify end state using `runner.exec(cmd) -> (rc, stdout, stderr)` inside the container."""
        ...
