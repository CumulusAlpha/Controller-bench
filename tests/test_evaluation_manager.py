"""Online scoring invariants shared by all task-based tracks."""

import json

import numpy as np
import pytest

from controller_bench.runtime.evaluation import EvaluationManager


def test_continuous_hold_ignores_post_terminal_samples_and_resets_between_episodes():
    manager = EvaluationManager()
    manager.check(lambda s: s["held"], hold_s=0.2)
    manager.score("touched", lambda s: s["held"], 15)
    manager.fail("broken", lambda s: s["broken"])
    manager.metric("held", "held")
    for i, held in enumerate([True, False, True, True, True]):
        assert not manager.done
        manager.step({"held": np.bool_(held), "broken": False}, time_s=i / 10)
    assert manager.done and manager.succeeded
    manager.step({"held": False, "broken": True}, time_s=0.5)
    result = manager.result(truncated=False)
    assert result["completion_time_s"] == 0.4
    assert result["stage_points"] == {"touched": 15, "completion": 85}
    assert result["score_0_100"] == 100
    assert result["metrics"] == {"held": True}
    assert result["failure_reason"] is None

    manager.reset(seed=42)
    assert not manager.done and manager.result(truncated=False) is None
    manager.check(lambda s: s["lift"])
    manager.step({"lift": True}, time_s=0)
    assert manager.succeeded
    fresh = manager.result(truncated=False)
    assert fresh["stage_points"] == {"completion": 100}
    assert fresh["metrics"] == {}


def test_failure_beats_success_and_timeout_on_same_sample():
    manager = EvaluationManager()
    manager.check(lambda s: s["aligned"])
    manager.fail("dropped", lambda s: s["dropped"])
    manager.step({"aligned": True, "dropped": True}, time_s=0.1)
    assert manager.done and not manager.succeeded
    result = manager.result(truncated=True)
    assert result["failure_reason"] == "dropped"
    assert result["success"] is False
    assert result["score_0_100"] == 0


def test_timeout_preserves_latched_points_and_peak_but_rechecks_final_stage():
    manager = EvaluationManager()
    manager.check(lambda s: s["z"] > 1.0)
    manager.score("lift", lambda s: s["z"] > 0.5, 20)
    manager.score("still_lifted", lambda s: s["z"] > 0.5, 30, final=True)
    manager.score("optional", lambda s: s["touch"], 5)
    manager.metric("height", "z")
    manager.metric("highest", "z", peak=True)
    manager.step({"z": np.float32(0.75)}, time_s=0.1)
    manager.step({"z": np.int64(0)}, time_s=0.2)
    result = manager.result(truncated=True)
    assert result["failure_reason"] == "timeout"
    assert result["stage_points"] == {"lift": 20, "still_lifted": 0, "optional": 0}
    assert result["score_0_100"] == 20
    assert result["metrics"] == {"height": 0, "highest": 0.75}
    assert result["missing_signals"] == []
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, None, "true", np.array([1.0])])
def test_invalid_required_signals_remain_incomplete_even_after_valid_samples(bad):
    manager = EvaluationManager()
    manager.check(lambda s: s["lift"])
    manager.fail("lost", lambda s: s["lost"])
    assert manager.result(truncated=True)["status"] == "incomplete"
    manager.step({"lift": bad}, time_s=0.1)
    manager.step({"lift": True, "lost": False}, time_s=0.2)
    assert not manager.done
    result = manager.result(truncated=True)
    assert result["status"] == "incomplete"
    assert result["missing_signals"] == ["lift", "lost"]
    assert result["failure_reason"] == "missing_observation"
    assert result["success"] is result["score_0_100"] is None


def test_predicate_registration_validation():
    manager = EvaluationManager()
    for value in [-1, np.nan, np.inf]:
        with pytest.raises(ValueError, match="hold_s"):
            manager.check(lambda _: True, hold_s=value)
        with pytest.raises(ValueError, match="points"):
            manager.score("touch", lambda _: True, value)
    manager.check(lambda _: True)
    with pytest.raises(ValueError, match="success check"):
        manager.check(lambda _: False)
