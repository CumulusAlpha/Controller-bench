# Track 5 — Functional Manipulation (Reserved)

Evaluates functional tool-use and assembly tasks (~12 scenes on Wuji Hand 2: hammer, screwdriver, tweezers, lock, peg-in-hole, etc.) with physics-grounded functional predicates.

Reserved core hooks already wired in `BaseTaskEnv`:
- `BackgroundSpec.mjcf_path` / `static_props` / `articulated_fixtures` / `cameras`
- `PromptContext.functional_checker_id` + `@register_functional_checker(...)`
- `BaseTaskEnv.check_functional_success(state)`
