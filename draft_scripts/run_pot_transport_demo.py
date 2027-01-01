"""Replay pot_transport on Motrix with both arms."""

from kitchen_demo import main

from controller_bench.tasks.pot_transport import PotTransportTask
from controller_bench.tasks.pot_transport_policy import ScriptPolicy

if __name__ == "__main__":
    main(PotTransportTask.task_id, ScriptPolicy)
