"""Replay bottle_scanning on Motrix with both arms."""

from kitchen_demo import main

from tracks.track5_functional.tasks.bottle_scanning import BottleScanningTask
from tracks.track5_functional.tasks.bottle_scanning.policy import ScriptPolicy

if __name__ == "__main__":
    main(BottleScanningTask.task_id, ScriptPolicy)
