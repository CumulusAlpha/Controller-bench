"""Run the single-arm two-push policy from the sampled inverted mug pose."""

import argparse
from pathlib import Path

from controller_bench.adapters import BaseAgent
from controller_bench.core.taxonomy import TrackId
from controller_bench.core.types import GoalSpec, Pose6D
from controller_bench.runners.task_runner import TaskDatasetBuilder, TaskEvaluator
from tracks.track4_language_atomic.tasks.mug_flipping import MugFlippingTask
from tracks.track4_language_atomic.tasks.mug_flipping.policy import ScriptPolicy


class FlipAgent(BaseAgent):
    def plan_goals(self, prompt, initial_state, available_skills):
        mug = initial_state.object_poses["mug"]
        return [
            GoalSpec(
                goal_id="flip",
                skill="mug_flipping",
                target_object_id="mug",
                target_object_pose=Pose6D(pos=mug.pos),
            )
        ]


def record(out, seed):
    track = TrackId.TRACK4_LANGUAGE_ATOMIC
    builder = TaskDatasetBuilder(track)
    episodes = builder.build(task_id=MugFlippingTask.task_id, seed=seed)
    dataset = builder.save_dataset(episodes, out / "dataset.json")
    evaluator = TaskEvaluator(track)
    policy = ScriptPolicy()
    try:
        report = evaluator.evaluate(
            builder.load_dataset(dataset)[1], policy, agent=FlipAgent(), backend_type="motrix"
        )
    finally:
        policy.close()
    evaluator.save_report(report, out)
    return report["episodes"][0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/mug_flipping"))
    args = parser.parse_args()
    result = record(args.output_dir, args.seed)
    print(args.output_dir / "eval_report.json", result["success"], result["steps_taken"])
