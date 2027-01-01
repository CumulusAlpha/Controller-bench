"""Replay water_filling on Motrix with both arms."""

from kitchen_demo import main

from controller_bench.tasks.water_filling import WaterFillingTask
from controller_bench.tasks.water_filling_policy import ScriptPolicy

if __name__ == "__main__":
    main(WaterFillingTask.task_id, ScriptPolicy)
