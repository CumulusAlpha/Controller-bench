# Track 6 — Video-conditioned manipulation

Load the same plugin as its language counterpart and supply a nonempty demonstration via `--demo-video`.
The scene, seed, goals, checker and budget stay fixed. The agent receives the video prompt.

The [hammer task](../track4_language_atomic/tasks/hammer_nail/) supports both Track 4 and Track 6.
The [paired Track 5/6 fixture](../../tests/fixtures/task_plugin.py) exercises the dual-arm path.

```bash
.venv/bin/cbench prepare track6 --task-module tracks.track4_language_atomic.tasks.hammer_nail \
  --task hammer_nail --seed 7 --demo-video "$DEMO_VIDEO" --output-dir runs/hammer_video
```
