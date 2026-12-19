"""Discover trusted, zero-argument environment generators in the gym."""

from importlib import import_module
from inspect import getmembers, isabstract, isclass
from pathlib import Path

from .types import ProceduralEnvGenerator

ENVS = Path(__file__).resolve().parents[1] / "envs"


def discover_envs(directory=ENVS) -> dict[str, ProceduralEnvGenerator]:
    root = Path(directory).resolve()
    found = {}
    for path in sorted(root.rglob("*.py")):
        if path.name.startswith("_") and path.name != "__init__.py":
            continue
        parts = path.relative_to(ENVS.parent).with_suffix("").parts
        module = import_module(".".join(parts[:-1] if parts[-1] == "__init__" else parts))
        for _, cls in getmembers(module, isclass):
            if cls.__module__ != module.__name__ or isabstract(cls) or not getattr(cls, "env_family", None):
                continue
            if not all(hasattr(cls, attr) for attr in ("generate", "verify", "supported_tiers")):
                continue
            if cls.env_family in found:
                raise ValueError(f"duplicate family: {cls.env_family}")
            obj = cls()
            # Self-enforce the contamination firewall for every discovered
            # family (all 50/50), even if a base class forgot to call it.
            def guarded_generate(seed, tier=1, _orig=obj.generate):
                from .firewall import enforce_task_firewall

                return enforce_task_firewall(_orig(seed, tier))

            obj.generate = guarded_generate
            found[cls.env_family] = obj
    return found
