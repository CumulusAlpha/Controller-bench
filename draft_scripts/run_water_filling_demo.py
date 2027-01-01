"""Replay water_filling on Motrix with both arms."""

from kitchen_demo import main

from tracks.track5_functional.tasks.water_filling import WaterFillingTask
from tracks.track5_functional.tasks.water_filling.policy import ScriptPolicy

if __name__ == "__main__":
    main(WaterFillingTask.task_id, ScriptPolicy)
