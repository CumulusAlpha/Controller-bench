"""Physical layout of the shared arm workbench and compatibility with tabletop scenes."""

import pytest

from controller_bench.core.scene import build_background_elements
from controller_bench.core.types import BackgroundSpec


def geometry(background):
    _, elements = build_background_elements(background)
    result = {g.get("name"): g for g in elements}
    assert len(elements) == len(result)
    return result


def z_bounds(geom):
    center = float(geom.get("pos").split()[2])
    half_height = float(geom.get("size").split()[-1])
    return center - half_height, center + half_height


@pytest.mark.parametrize("height", [0, 0.824])
def test_workbench_supports_and_floor(height):
    bg = BackgroundSpec.workbench(static_props=[{"name": "fixture"}])
    bg.table_height = height
    bg.table_center_xy = [0.3, -0.1]
    bg.table_size_xy = [1.3, 0.82]
    geoms = geometry(bg)
    assert "fixture" in geoms
    assert z_bounds(geoms["bench_table"])[1] == pytest.approx(height)
    floor = float(geoms["bench_floor"].get("pos").split()[2])
    assert floor == pytest.approx(height - 0.824)
    corners = [name.removeprefix("bench_leg_") for name in geoms if name.startswith("bench_leg_")]
    assert len(corners) == 4
    positions = set()
    for corner in corners:
        z = floor
        for part in ("foot", "stem", "leg"):
            geom = geoms[f"bench_{part}_{corner}"]
            xy = tuple(map(float, geom.get("pos").split()[:2]))
            positions.add(xy)
            bottom, top = z_bounds(geom)
            assert bottom == pytest.approx(z)
            z = top
        assert z == pytest.approx(z_bounds(geoms["bench_apron"])[0])
    assert len(positions) == 4
    assert all(abs(x - 0.3) < 0.65 and abs(y + 0.1) < 0.41 for x, y in positions)
    assert z_bounds(geoms["bench_apron"])[1] == pytest.approx(z_bounds(geoms["bench_table"])[0])


def test_legacy_tabletop_unchanged():
    geoms = geometry(BackgroundSpec(preset="tabletop"))
    assert set(geoms) == {"bench_floor", "bench_table"}
    assert geoms["bench_floor"].get("pos") == "0 0 -0.05"


@pytest.mark.parametrize("task_id", ["mug_flipping", "mug_hanging"])
def test_mug_tasks_leave_space_behind_table(task_id):
    from controller_bench.core.taxonomy import TrackId
    from tracks.track4_language_atomic.tasks.mug_flipping import MugFlippingTask
    from tracks.track4_language_atomic.tasks.mug_hanging import MugHangingTask

    task = MugFlippingTask() if task_id == "mug_flipping" else MugHangingTask()
    scene = task.build_episode(TrackId.TRACK4_LANGUAGE_ATOMIC, seed=7).scene
    bg = scene.background
    _, elements = build_background_elements(bg)
    table = next(g for g in elements if g.get("name") == "bench_table")
    counter = next(g for g in elements if g.get("size") == "2.5 0.262 0.024")

    def y_edge(geom, sign):
        return float(geom.get("pos").split()[1]) + sign * float(geom.get("size").split()[1])

    assert y_edge(table, -1) - y_edge(counter, 1) == pytest.approx(0.82)
    if task_id == "mug_hanging":
        tree = next(g for g in elements if g.get("name") == "mug_tree")
        assert list(map(float, tree.get("pos").split())) == pytest.approx([0.075, 0.575, 0])
