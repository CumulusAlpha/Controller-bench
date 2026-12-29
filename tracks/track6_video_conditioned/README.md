# Track 6 — Video-Conditioned Functional Manipulation

Provide a demonstration with `--demo-video`. Reuse the Track 5 plugin, scene, seed and checker. A video-aware agent consumes the path and stage annotations.

Use `cbench prepare track6 --list-tasks --task-module <module>` to discover tasks.
See the [shared manager architecture and CLI](../../docs/task_managers.md) for plugin registration, evaluation and reporting.
The production registry is empty until a plugin is loaded.
