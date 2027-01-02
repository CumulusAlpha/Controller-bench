# Controller-bench

A unified 6-Track benchmark for **Generalist Dexterous Controllers (S0)** and **Agent + S0** systems, built on **[`unilab[motrix]`](https://github.com/unilabsim/UniLab)** (MotrixSim physics backend via UniSim's `SimBackend` contract).

---

## Architecture Overview

```text
Controller-bench/
├── configs/
│   ├── sim/                 # unilab_motrix.yaml (default simulation config)
│   ├── arms/                # Arm models, home joints and base orientation
│   ├── hands/               # Hand models and arm-to-hand mounts
│   └── splits/              # Cross-cutting generalization splits (id, unseen_*, physics_shift)
├── assets/                  # Each category has paired mjcf/ and meshes/ directories
├── data/                    # (git-ignored) raw datasets + processed Track datasets + logs
├── src/cbench_worker/       # Standalone standard-library S0 server and wire protocol
├── src/controller_bench/
│   ├── core/                # Taxonomy, schemas, MJCF scene composer, UniLabSimWrapper, BaseTaskEnv
│   ├── adapters/            # Anti-leakage ObsFilter, GoalFormatter, In-process & Unix Socket S0 API, Agent API
│   ├── tasks/               # Shared task API, registry and sampling
│   ├── runtime/             # Manager lifecycle, Agent plans, filtered S0 execution and online checks
│   ├── runners/             # Track 1–3 S0Runner and Track 4–6 task preparation and evaluation
│   ├── metrics/             # Stratified aggregators (Skill, Split, Chain K, Robustness AUC) & Markdown reports
│   └── data_pipeline/       # Unified loaders for DexterHand, DexHOI, and h2r-bench set2-v0.0
├── tracks/
│   ├── track1_atomic/                  # [Active] prepare_dataset.py + eval.py
│   ├── track2_compositional/           # [Active] prepare_dataset.py + eval.py
│   ├── track3_interactive_robustness/  # [Active] prepare_dataset.py + eval.py
│   ├── track4_language_atomic/         # Single-arm language tasks and policies
│   ├── track5_functional/              # Dual-arm language tasks and policies
│   └── track6_video_conditioned/       # [Plugin] Video prompts with shared functional checks
├── baselines/               # Example out-of-process Unix socket S0 worker
└── tests/                   # Contract, anti-leakage, IPC, and UniLab[Motrix] integration tests
```

### Key Design Principles

1. **UniLab[`motrix`] Simulation Backbone**:
   - All tasks run through `UniLabSimWrapper`. The default backend and simulation parameters are loaded from `configs/sim/unilab_motrix.yaml`, and `--backend` can override the backend for a run.
2. **Taxonomy-Enforced Anti-Leakage Evaluation**:
   - Every S0 controller declares a `ControllerManifest(goal_type, obs_modality, generalist_level)`.
   - `ObsFilter` and `GoalFormatter` strictly strip undeclared observations (e.g., `vision_rgbd` / `tactile` / `proprio_only` never receive privileged object poses) and group leaderboard reports by information bucket.
3. **Dual-Mode S0 Controller Integration**:
   - **Mode A (In-process Python)**: subclass `S0Controller` for fast local iteration.
   - **Mode B (Out-of-process Unix Socket)**: connect external S0 policies in isolated virtualenvs/containers over `AF_UNIX` using the [standalone cbench_worker server and policy example](baselines/README.md).
   - [SimToolReal and local language planning](baselines/simtoolreal/README.md) use the shared policy scheduler. Clone with `--recurse-submodules` or run `git submodule update --init --recursive` to get the pinned SimToolReal fork. Set `--physics-hz 600` for exact 20/50/60 Hz decisions on the default 50 Hz scoring grid.
4. **Manager-based task plugins for Tracks 4–6**
   - Load a trusted Python task module explicitly with `--task-module` for both preparation and evaluation.
   - `BackgroundSpec` supplies scene configuration to the existing backend.
   - `PromptContext` (`language_instruction`, `demo_video_path`, `functional_checker_id`)
   - `check_functional_success()` + `@register_functional_checker(...)`
   - The default hand is **Wuji Hand 2.2** (`configs/hands/wuji2.yaml`).
   - [Arm and hand actions](docs/arm_actions.md) support joint and end-effector commands with the UR5e, KUKA iiwa 14 and Flexiv Rizon 4 arms mounted with Wuji 2.2. See [asset layout](assets/README.md).

---

## Task directory

[Track 4](tracks/track4_language_atomic/) uses one arm. [Track 5](tracks/track5_functional/) uses two.
[Track 6](tracks/track6_video_conditioned/) reuses task plugins with video prompts.
Each task directory contains `task.py`, `policy.py` and a README describing the checker and script limitations.
The framework in `src/controller_bench/tasks/` only provides shared APIs.

After updating an existing editable checkout, run `uv pip install --no-deps -e .` once so the CLI can import `tracks`.
Pass the same package to `prepare` and `eval`, for example `--task-module tracks.track4_language_atomic.tasks.mug_flipping`.
Regenerate datasets for tasks moved from Track 5 to Track 4. The track ID is stored in each episode.

| Task ID | Track | Success condition | Verification |
| --- | --- | --- | --- |
| [`mug_flipping`](tracks/track4_language_atomic/tasks/mug_flipping/) | 4 | Turn an inverted mug upright and keep it stable on its base for 15 consecutive samples. | [Motrix tests](tests/test_mug_flipping.py) replay arm commands at selected starting positions. |
| [`hammer_nail`](tracks/track4_language_atomic/tasks/hammer_nail/) | 4, 6 | Drive the nail into the block with the mallet, then lift the mallet clear. | [Strike and withdrawal tests](tests/test_hammer_nail.py) on the wooden table. |
| [`mug_hanging`](tracks/track4_language_atomic/tasks/mug_hanging/) | 4 | Hang the mug by its handle on one peg and release it for a stable half second. | [Release diagnostic](scripts/run_mug_hanging_demo.py) starts scoring with the peg already through the handle. |
| [`tube_insert`](tracks/track4_language_atomic/tasks/tube_insert/) | 4 | Insert the capped tube bottom first into the requested slot and keep it stable on the bottom plate for half a second. | [Release diagnostic](scripts/run_tube_insert_demo.py) starts scoring above the specified opening. |
| [`pot_transport`](tracks/track5_functional/tasks/pot_transport/) | 5 | Carry a level pot by both handles and set it down in the target circle. | [Bimanual reach probe](draft_scripts/probe_kitchen_reach.py) |
| [`bottle_scanning`](tracks/track5_functional/tasks/bottle_scanning/) | 5 | Hold the bottle and reader off the table and aim at the barcode. | [Bimanual reach probe](draft_scripts/probe_kitchen_reach.py) |
| [`pan_stirring`](tracks/track5_functional/tasks/pan_stirring/) | 5 | Steady the pan and stir a full turn, moving at least two ingredients. | [Bimanual reach probe](draft_scripts/probe_kitchen_reach.py) |
| [`water_filling`](tracks/track5_functional/tasks/water_filling/) | 5 | Turn the cross handle, fill the Wuji Bench glass to 150 ± 10 mL and shut off the water. | [Bimanual Motrix rollout](draft_scripts/run_water_filling_demo.py) |
| [`shape_placement`](tracks/track5_functional/tasks/shape_placement/) | 5 | Seat all four pieces in their matching slots and keep them stable together. | [Bimanual Motrix rollout](scripts/run_shape_placement_demo.py) |

---

## Quick Start

```bash
# 1. Install environment with UniLab[Motrix]
uv sync --python 3.11 --extra dev

# 2. Prepare Track 1, 2, 3 standardized datasets
uv run python tracks/track1_atomic/prepare_dataset.py --num-pairs 500
uv run python tracks/track2_compositional/prepare_dataset.py --num-chains 120
uv run python tracks/track3_interactive_robustness/prepare_dataset.py --episodes-per-suite 40

# 3. Evaluate a built-in controller (or connect an external worker via --socket)
uv run python tracks/track1_atomic/eval.py --controller hold --max-episodes 20
uv run python tracks/track2_compositional/eval.py --controller reactive --max-episodes 12
uv run python tracks/track3_interactive_robustness/eval.py --controller hold --max-episodes 12

# Or via unified CLI:
uv run cbench prepare track1 --num-pairs 100
uv run cbench eval track1 --controller hold --max-episodes 10
```

---

## Dataset Sources & Attribution

- **`DexterHand`** (`pku-mocca/DexterHand`, Apache-2.0): continuous single-hand in-hand manipulation over 7 primitive object classes (`Cuboid`, `Cylinder`, `Plate`, `Prism`, `Ring`, `RubiksCube`).
- **`DexHOI`** (`Leiyao-Cui/DexHOI`, CC-BY-NC-4.0): lightweight subset (hand reconstruction + 6D object poses + `.glb` object meshes across 16 subjects × 17 dexterous tasks).
- **`OakInk-v2` & `TACO` (`set2-v0.0`) — Attribution to `DexRetargetBench/h2r-bench`**:
  - The curated `set2-v0.0` segment lists (`oakink2` 1,800 included stages and `taco` 2,107 included bimanual sequences), raw dataset download workflow, and preprocessing schema used in `Controller-bench` are derived from **[DexRetargetBench/h2r-bench](https://github.com/DexRetargetBench/h2r-bench)** (Apache License 2.0, Copyright 2026 Mingrui Yu).
  - The out-of-process Unix socket length-framed JSON protocol in `src/cbench_worker/wire_protocol.py` is likewise inspired by `h2r-bench`'s `h2r_io` client design.
  - Upstream raw datasets (`kelvin34501/OakInk-v2`, `leolyliu/TACO`) retain their respective original licenses.

### How Track 1, Track 2, and Track 3 Reuse These Datasets

| Track | Role of Shared Datasets | Output Artifact |
| --- | --- | --- |
| **Track 1 (Atomic)** | **Slice** single-step `(Init -> Goal)` atomic transitions across 5 skills + build `grasp_library.json` | `data/processed/track1_atomic/dataset.json` |
| **Track 2 (Compositional)** | **Chain** continuous trajectories (`DexterHand`/`DexHOI` keyframes + `OakInk-v2` multi-stage `seq_key`) & Grasp-Graph walks into non-reset $K \in \{3, 5, 10\}$ sequences | `data/processed/track2_compositional/dataset.json` |
| **Track 3 (Interactive & Robustness)** | **Branch + Perturb** Track 1/2 episodes with deterministic `EventSchedule`s (`3A` mid-episode goal switch, `3B` external wrench ladder, `3C` physics shift & actuator fault ladder) | `data/processed/track3_interactive_robustness/dataset.json` |
