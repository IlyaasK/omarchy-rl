"""Common gates for procedural data. Run builders with python -m data_factory.NAME."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from core.firewall import ContaminationFirewall
from core.types import TaskInstance

DATA = Path(__file__).resolve().parents[1] / "datasets"
SEEDS = {
    "train": range(100_000, 500_000),
    "val": range(10_000, 100_000),
    "sft": range(500_000, 600_000),
    "anchor": range(600_000, 700_000),
    "release": range(800_000, 900_000),
}


def digest(row):
    return hashlib.sha256(json.dumps(row, sort_keys=True, allow_nan=False).encode()).hexdigest()


def check(task, kind, texts=()):
    if type(task.seed) is not int or task.seed not in SEEDS[kind]:
        raise ValueError(f"{kind} seed outside partition: {task.seed}")
    gate = ContaminationFirewall(kind if kind in ("val", "release") else ("train" if kind not in ("sft", "anchor") else kind))

    # Check the full task with its private verifier context, then check each
    # public turn separately. A completion may itself contain the repair.
    def require(instance):
        report = gate.check_instance(instance)
        if not report.passed:
            raise ValueError(f"{task.task_id}: {report.reasons}")

    require(task)
    for text in dict.fromkeys(texts):
        if text != task.prompt:
            require(TaskInstance(task.env_family, task.seed, task.tier, task.task_id, text))


def read(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def write(name, rows):
    DATA.mkdir(exist_ok=True)
    with NamedTemporaryFile("w", dir=DATA, delete=False) as out:
        path = Path(out.name)
        try:
            for row in rows:
                print(
                    json.dumps(
                        row,
                        ensure_ascii=False,
                        allow_nan=False,
                        indent=2 if name.endswith(".json") else None,
                    ),
                    file=out,
                )
            out.close()
            path.replace(DATA / name)
        finally:
            path.unlink(missing_ok=True)
