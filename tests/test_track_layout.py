"""Production packages must agree with the registry, replay and arm configuration."""

from importlib import import_module
from pkgutil import iter_modules

import pytest

from controller_bench.core.taxonomy import TrackId
from controller_bench.runners.task_runner import TaskDatasetBuilder
from controller_bench.runtime.managers import DescManager, SceneManager
from controller_bench.tasks import get_task, list_tasks

T4 = TrackId.TRACK4_LANGUAGE_ATOMIC
T5 = TrackId.TRACK5_FUNCTIONAL


@pytest.mark.parametrize(
    "track, names",
    [
        (T4, {"hammer_nail", "mug_flipping", "mug_hanging", "tube_insert"}),
        (T5, {"shape_placement", "pot_transport", "bottle_scanning", "pan_stirring", "water_filling"}),
    ],
)
def test_track_packages(track, names, tmp_path):
    package = import_module(f"tracks.{track.value}.tasks")
    packages = {m.name for m in iter_modules(package.__path__) if m.ispkg}
    assert names <= packages
    other = T5 if track == T4 else T4
    builder = TaskDatasetBuilder(track)
    for name in sorted(packages):
        module = f"{package.__name__}.{name}"
        import_module(module)
        assert name in list_tasks(track) and name not in list_tasks(other)
        assert type(get_task(name)).__module__ == module + ".task"
        assert import_module(module + ".policy").ScriptPolicy
        ep = builder.build(task_id=name, seed=7)[0]
        assert (ep.scene.hand_mode == "bimanual") == (track == T5)
        if name == "shape_placement":
            assert len(ep.goals) == 4
        assert builder.build(task_id=name, seed=7) == [ep]
        path = builder.save_dataset([ep], tmp_path / name / "dataset.json")
        assert builder.load_dataset(path)[1] == [ep]
        desc = DescManager()
        desc.configure(ep)
        assert desc.prompt.language_instruction and not desc.prompt.functional_checker_id
        assert not desc.prompt.functional_checker_params
        with pytest.raises(ValueError, match="Unknown task"):
            TaskDatasetBuilder(other).build(task_id=name)
        ep.scene.hand_mode = "bimanual" if track == T4 else "single_right"
        with pytest.raises(ValueError, match="scene"):
            SceneManager().configure(ep)


def test_single_arm_replay_requires_the_original_checker():
    from tracks.track4_language_atomic.tasks.hammer_nail import HammerNailTask

    episode = TaskDatasetBuilder(T4).build(task_id=HammerNailTask.task_id)[0]
    episode.prompt.functional_checker_id = None
    with pytest.raises(ValueError, match="checker"):
        SceneManager().configure(episode)
