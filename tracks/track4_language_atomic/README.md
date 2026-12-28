# Track 4 — Language-Conditioned Atomic Control (Reserved)

Evaluates Part II (`High-level LLM/VLM Agent + Frozen S0`) on ~300 natural-language instructions over tabletop/background scenes, measuring `API Validity` and `Oracle-LLM Gap` via `controller_bench.adapters.OracleAgent`.

Reserved core hooks already wired in `BaseTaskEnv`:
- `BackgroundSpec` (tabletop/workbench/distractors/cameras)
- `PromptContext.language_instruction`
- `BaseAgent` & `OracleAgent`
