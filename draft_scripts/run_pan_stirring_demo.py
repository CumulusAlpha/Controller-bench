"""Replay pan_stirring on Motrix with both arms."""

from kitchen_demo import main

from controller_bench.tasks.pan_stirring import PanStirringTask
from controller_bench.tasks.pan_stirring_policy import ScriptPolicy

if __name__ == "__main__":
    main(PanStirringTask.task_id, ScriptPolicy)
