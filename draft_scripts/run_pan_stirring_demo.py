"""Replay pan_stirring on Motrix with both arms."""

from kitchen_demo import main

from tracks.track5_functional.tasks.pan_stirring import PanStirringTask
from tracks.track5_functional.tasks.pan_stirring.policy import ScriptPolicy

if __name__ == "__main__":
    main(PanStirringTask.task_id, ScriptPolicy)
