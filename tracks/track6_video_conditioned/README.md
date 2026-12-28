# Track 6 — Video-Conditioned Functional Manipulation (Reserved)

Directly reuses Track 5's scenes, backgrounds, and functional checkers, replacing language instructions with human demonstration videos to measure the `Video-to-Language Performance Gap`.

Reserved core hooks already wired in `BaseTaskEnv`:
- `PromptContext.demo_video_path` & `PromptContext.demo_stage_annotations`
- Direct reuse of Track 5 `SceneSpec` & `check_functional_success(state)`
