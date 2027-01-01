"""Replay bottle_scanning on Motrix with both arms."""

from kitchen_demo import main

from controller_bench.tasks.bottle_scanning import BottleScanningTask
from controller_bench.tasks.bottle_scanning_policy import ScriptPolicy

if __name__ == "__main__":
    main(BottleScanningTask.task_id, ScriptPolicy)
