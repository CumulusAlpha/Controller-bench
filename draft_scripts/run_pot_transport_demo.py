"""Replay pot_transport on Motrix with both arms."""

from kitchen_demo import main

from tracks.track5_functional.tasks.pot_transport import PotTransportTask
from tracks.track5_functional.tasks.pot_transport.policy import ScriptPolicy

if __name__ == "__main__":
    main(PotTransportTask.task_id, ScriptPolicy)
