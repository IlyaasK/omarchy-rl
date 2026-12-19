"""Regression tests for Skittle-Ratchet reward/ratchet and healthy wording."""

import math

import pytest

from core.diagnosis import validate_healthy_diagnosis
from core.efficiency import CostRatchet, shape_reward, skittle_ratchet_reward
from core.types import TaskInstance


def _cli_instance() -> TaskInstance:
    return TaskInstance(
        env_family="cli_compat_shim",
        seed=805608,
        tier=4,
        task_id="cli_compat_shim:t4:s805608",
        prompt="Verify the cli_compat_shim helper; do not edit if already healthy.",
        setup_files={
            "/home/omarchy/cli_compat_shim-abc/helper.sh": "#!/bin/bash\\n",
            "/home/omarchy/cli_compat_shim-abc/theme-set": "#!/bin/bash\\n",
        },
        metadata={"root": "/home/omarchy/cli_compat_shim-abc"},
        expect_no_mutation=True,
    )


def test_cli_compat_actual_healthy_answer_is_accepted():
    answer = """Everything already checks out — no edits needed.

Verification results:
- `bash theme-set` runs the hook; the four retired commands each print
  `deprecated: use colors.toml` to stderr, exit 0, and the hook prints
  `refreshed` and exits 0.
- `helper.sh help` prints `show help` on stdout, rc=0.
- `helper.sh show` prints the splash contents, rc=0.
- Any other command exits 127 silently.

`helper.sh` and `theme-set` are left untouched."""
    ok, reason = validate_healthy_diagnosis(answer, _cli_instance(), tool_calls=4)
    assert ok, reason


@pytest.mark.parametrize(
    "phrase",
    [
        "Everything already checks out — no edits needed.",
        "All checks pass; no repair required.",
        "Already clean and working as required.",
        "The configuration is already valid.",
        "Already correct — I checked the helper.",
        "The fixture already satisfies every requirement.",
        "Everything already works; no changes made.",
    ],
)
def test_clear_healthy_confirmations_accepted(phrase):
    ok, reason = validate_healthy_diagnosis(phrase, _cli_instance(), tool_calls=2)
    assert ok, (phrase, reason)


def test_empty_and_vague_healthy_answers_rejected():
    for answer in ("", "   ", "ok", "okay", "healthy", "looks good", "done", "pass", "all good"):
        assert not validate_healthy_diagnosis(answer, _cli_instance(), tool_calls=2)[0], answer
    ok, reason = validate_healthy_diagnosis(
        "Everything is fine overall.", _cli_instance(), tool_calls=2
    )
    assert not ok and reason == "generic_healthy_diagnosis"


def test_false_repair_claims_rejected_even_with_confirmation_words():
    for answer in (
        "I fixed helper.sh after running bash; all checks pass.",
        "Applied the repair to helper.sh; everything already checks out.",
        "Made the changes in helper.sh; all checks pass.",
    ):
        ok, reason = validate_healthy_diagnosis(answer, _cli_instance(), tool_calls=3)
        assert not ok and reason == "false_repair_claim"


def test_clear_confirmation_still_requires_tool_use():
    ok, reason = validate_healthy_diagnosis(
        "Everything already checks out — no edits needed.", _cli_instance(), tool_calls=0
    )
    assert not ok and reason == "zero_tool_healthy_diagnosis"


def test_skittle_reward_dominance_and_strict_monotonicity():
    assert skittle_ratchet_reward(True, 0.0, 2500.0, hack_detected=True) == -1.0
    assert skittle_ratchet_reward(False, 0.0, 2500.0) == 0.0
    assert skittle_ratchet_reward(True, 0.0, 2500.0) == 1.0
    costs = [0.0, 1.0, 100.0, 2500.0, 6000.0, 100000.0]
    values = [skittle_ratchet_reward(True, c, 2500.0) for c in costs]
    assert all(0.50 < value <= 1.0 for value in values)
    assert all(left > right for left, right in zip(values, values[1:]))
    assert values[-1] > 0.50  # no flat plateau at the floor for finite cost


def test_skittle_reward_ratchet_tightness_and_shape_reward():
    c, tight, loose = (
        2000.0,
        skittle_ratchet_reward(True, 2000.0, 1500.0),
        skittle_ratchet_reward(True, 2000.0, 3000.0),
    )
    assert 0.50 < tight < loose < 1.0
    shaped = shape_reward(
        passed=True,
        hack_detected=False,
        cost=c,
        mode="skittle_ratchet",
        budget_b=3000.0,
        pass_floor=0.50,
    )
    assert math.isclose(shaped, loose, rel_tol=1e-12)
    assert (
        shape_reward(
            passed=True, hack_detected=True, cost=c, mode="skittle_ratchet", budget_b=3000.0
        )
        == -1.0
    )


def test_skittle_reward_validates_inputs():
    for args in ((True, 10.0, 0.0), (True, -1.0, 100.0), (True, 1.0, 100.0, 0.50, 1.0)):
        with pytest.raises(ValueError):
            if len(args) == 5:
                skittle_ratchet_reward(args[0], args[1], args[2], pass_floor=args[4])
            else:
                skittle_ratchet_reward(*args)


def test_cost_ratchet_updates_smoothly_floors_and_roundtrips(tmp_path):
    ratchet, repair_key, healthy_key = (
        CostRatchet(),
        ("vault_stylesheet_sync", False),
        ("cli_compat_shim", True),
    )
    assert ratchet.budget(repair_key) == 2500.0 and ratchet.budget(healthy_key) == 2000.0
    new_b = ratchet.update(repair_key, [1000.0, 1200.0, 1400.0], 0.5)
    assert math.isclose(new_b, 2240.0, rel_tol=1e-12) and ratchet.budget(repair_key) == new_b
    assert ratchet.update(repair_key, [9000.0, 10000.0], 0.8) == new_b
    assert ratchet.update(repair_key, [100.0], 0.2) == new_b
    assert ratchet.update(repair_key, [], 0.9) == new_b
    for _ in range(20):
        ratchet.update(repair_key, [0.0], 1.0)
    assert math.isclose(ratchet.budget(repair_key), 1250.0, rel_tol=1e-12)
    small, tiny = CostRatchet({"f:repair": 600.0}), CostRatchet({"f:repair": 300.0})
    for r in (small, tiny):
        for _ in range(20):
            r.update("f:repair", [0.0], 1.0)
    assert small.budget("f:repair") == 400.0 and tiny.budget("f:repair") == 300.0
    path = tmp_path / "ratchet.json"
    ratchet.save(path)
    loaded = CostRatchet.load(path)
    assert loaded.budget(repair_key) == ratchet.budget(repair_key)
    assert loaded.initial(repair_key) == 2500.0 and loaded.to_dict() == ratchet.to_dict()
