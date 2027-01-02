---
name: paseo-controller-bench
description: Controller Bench 灵巧手控制器评测与自动化科研编排
---

# Controller Bench Paseo Orchestrator

## Scope

- Repository: `/Users/cumulusalpha/上学/motrixbench`
- Primary development host: `motphys`
- Local CPU fallback: `CumulusAlpha的MacBook Air`
- GPU hosts: `A800motphys`, `4090indust`, `xiaweiji`
- PI is the only writer of the experiment ledger.

## Communication

Create attached children with `subscribe: true` and use durable subscriptions for
passive completion notifications. Do not poll agent activity. GLM is handed off
through its final reply only. Never call `get_agent_activity` for GLM.

Every GLM task must require a final reply of at most 15 lines with:

```text
STATUS: PASS | FAIL | RUNNING
COMMANDS: exact commands executed
RESULTS: pass/fail counts or key metrics
ARTIFACTS: generated file paths
ERRORS: only when FAIL, with at most the last 20 decisive lines
```

## State machine

### PLAN

PI records the repository path, branch, baseline SHA, Python and simulator
versions, available hosts, hand/engine matrix, candidate files and worktree
ownership. Scientist records a falsifiable hypothesis, physical mechanism,
paired intervention, expected metric direction and disconfirmation criteria.
No files are modified.

### PREREGISTER

PI creates an immutable `run_id` and freezes the baseline SHA, controller and
task configuration, engine settings, contact parameters, timestep, metrics,
random seeds, stage budgets, artifact directory and stop conditions. Only PI
may append to the ledger.

### CODE

PI creates isolated Paseo worktrees. Hydrogen owns harness, evaluation, sweep,
statistics and plotting files. Sol owns controller, physics interfaces and
complex refactors. Parallel work requires separate worktrees or an explicit
disjoint file map. Neither agent may edit metrics, rules, seeds, baseline data
or the ledger.

### ADVERSARIAL TEST

GLM runs tests, static checks, invariant and boundary tests, seed/configuration
checks and the smallest CPU smoke run. GLM may edit test files and generated
artifacts. GLM may not edit production code to make a test pass. Any FAIL blocks
Stage 0.

### STAGED RUN

- Stage 0 runs the preregistered smoke configuration for baseline and candidate.
- Stage 1 runs the preregistered reduced sweep and seed subset.
- Stage 2 runs the complete preregistered engine, hand, contact and seed matrix.

Promotion requires a passing previous stage, unchanged baseline and rules,
complete metadata, valid artifacts, and remaining budget.

### ANALYZE & DECIDE

Scientist analyzes effect size, uncertainty, paired recovery, cross-engine
divergence, cross-hand degradation and failure clusters. Carbon independently
reviews six-role experiments. PI records GO, HOLD or NO-GO and appends the
decision with artifact checksums.

## Role modes

Four-role mode uses PI, Scientist, one coder and GLM. Use it for a single-hand
or single-engine change with low scientific risk. Six-role mode adds Carbon and
the second coder for new controllers, cross-engine or cross-hand claims,
precision-contact tasks, paired interventions, and publishable results.

## Host scheduling

- MacBook Air handles planning, audits, unit tests, CPU smoke and reduced runs.
- `motphys` is the primary development machine for the main checkout, worktrees,
  integration tests and controller/simulator interface work.
- Production code edits, dependency changes, tests, builds and benchmark runs
  should target `motphys:~/Controller-bench` first. Use the MacBook Air for
  planning, read-only inspection and the documented fallback when `motphys` is
  unavailable.
- `A800motphys` handles large GPU sweeps. Every process sets an explicit,
  non-overlapping `CUDA_VISIBLE_DEVICES` value.
- `4090indust` handles targeted single-GPU evaluations until its capacity is
  confirmed.
- `xiaweiji` handles on-demand overflow or independent reproduction.

If a remote host is offline, preserve the same `run_id`, SHA, config and seeds.
Run only the preregistered CPU fallback, label incomplete GPU work as deferred,
and resume the missing stage after recovery. Never relabel CPU output as GPU
output and never create a duplicate run for the same preregistration.

Register `motphys` at the daemon level after its SSH endpoint and daemon port
are confirmed:

```bash
paseo --host <local-daemon> host add <motphys-ssh-endpoint> --label motphys
```

The repository files cannot register a host or infer its SSH endpoint.

## Hard stops

Stop on evaluation-rule drift, baseline non-reproducibility, version drift,
duplicate `run_id`, budget overrun, unbound GPU allocation, missing metadata,
GLM production-code edits, concurrent overlapping edits, ledger conflicts, or
unauthorized push/merge/delete operations.
