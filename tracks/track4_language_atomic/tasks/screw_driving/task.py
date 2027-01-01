"""Drive a captive right-hand screw with a free flat-blade screwdriver."""

from typing import ClassVar

from controller_bench.core.registry import register_functional_checker
from controller_bench.tasks import register_task

from ...turn_task import TurnTask, measure


@register_task
class ScrewDrivingTask(TurnTask):
    task_id = "screw_driving"
    available_skills = (task_id,)
    functional_checker_id = "screw_driving_seated"
    key = False
    instruction = (
        "Turn the screwdriver clockwise as viewed from its handle. Drive the screw "
        "down two full turns, then hold steady."
    )
    metrics = ("depth_mm",)
    thresholds: ClassVar[dict] = {"min_deg": 180, "min_depth_mm": 2}

    @staticmethod
    def complete(m, p):
        return bool(
            m
            and not m["dropped"]
            and m["turn_deg"] >= p["min_deg"] - 1e-9
            and m["depth_mm"] >= p["min_depth_mm"] - 1e-9
            and m["speed_rad_s"] <= p["max_speed_rad_s"]
        )


@register_functional_checker(ScrewDrivingTask.functional_checker_id)
def seated(state, episode):
    return ScrewDrivingTask.complete(
        measure(state, episode), episode.prompt.functional_checker_params
    )
