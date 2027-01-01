"""Insert a flat house key and turn it in a horizontal cylinder lock."""

from typing import ClassVar

from controller_bench.core.registry import register_functional_checker
from controller_bench.tasks import register_task

from ...turn_task import TurnTask, measure


@register_task
class KeyUnlockingTask(TurnTask):
    task_id = "key_unlocking"
    available_skills = (task_id,)
    functional_checker_id = "key_unlocking_plug"
    key = True
    instruction = (
        "Insert the flat brass key beside the lock and turn it clockwise a quarter turn as viewed "
        "from the handle. Keep the key inserted and hold the lock steady in the unlocked position."
    )
    metrics = ("insertion_mm", "engaged")
    thresholds: ClassVar[dict] = {
        "min_deg": 85,
        "entry_deg": 5,
        "max_deg": 95,
        "socket_mm": 24,
        "min_insertion_mm": 20,
        "clearance_mm": 1.5,
        "alignment_deg": 6,
    }

    @staticmethod
    def complete(m, p):
        return bool(
            m
            and not m["dropped"]
            and m["engaged"]
            and p["min_deg"] - 1e-9 <= m["turn_deg"] <= p["max_deg"] + 1e-9
            and m["speed_rad_s"] <= p["max_speed_rad_s"]
        )


@register_functional_checker(KeyUnlockingTask.functional_checker_id)
def unlocked(state, episode):
    return KeyUnlockingTask.complete(
        measure(state, episode), episode.prompt.functional_checker_params
    )
