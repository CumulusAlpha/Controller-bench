"""Repository asset paths must work without the original developer's home directory."""

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from controller_bench.core.registry import REPO_ROOT, load_robot_config
from controller_bench.core.scene import (
    build_object_element,
    compose_scene_mjcf,
    resolve_robot_mjcf,
    resolve_wuji2_right,
)
from controller_bench.core.taxonomy import TrackId
from controller_bench.core.types import SceneSpec
from tracks.track4_language_atomic.tasks.hammer_nail import HammerNailTask
from tracks.track5_functional.tasks.shape_placement import ShapePlacementTask

ASSETS = REPO_ROOT / "assets"


def test_category_pairs():
    for category in ASSETS.iterdir():
        if not category.is_dir():
            continue
        assert (category / "mjcf").is_dir(), category
        assert (category / "meshes").is_dir(), category
        referenced = set()
        # The sorter loads its loose pieces from ObjectSpec at scene assembly time.
        if category.name == "tools":
            scene = ShapePlacementTask().build_episode(TrackId.TRACK5_FUNCTIONAL).scene
            for obj in scene.objects:
                meshes, _ = build_object_element(obj)
                for mesh in meshes:
                    path = Path(mesh.attrib["file"]).resolve(strict=True)
                    assert path.is_relative_to(category / "meshes")
                    referenced.add(path)
        for xml in (category / "mjcf").rglob("*.xml"):
            root = ET.parse(xml)
            compiler = root.find("compiler")
            meshdir = compiler.get("meshdir", "") if compiler is not None else ""
            assert not Path(meshdir).is_absolute()
            for node in root.findall("asset/mesh[@file]"):
                file = Path(node.attrib["file"])
                assert not file.is_absolute()
                mesh = (xml.parent / meshdir / file).resolve(strict=True)
                assert mesh.is_relative_to(category / "meshes"), mesh
                referenced.add(mesh)
            for node in root.findall("asset/model[@file]"):
                file = Path(node.attrib["file"])
                assert not file.is_absolute()
                assert (xml.parent / file).resolve(strict=True).is_relative_to(category / "mjcf")
        for file in category.rglob("*"):
            if file.suffix.lower() in {".stl", ".obj"}:
                assert file in referenced, file


@pytest.mark.parametrize("robot_id", ["wuji2", "ur5e_wuji2"])
def test_robot_uses_local_meshes(robot_id, tmp_path, monkeypatch):
    monkeypatch.delenv("WUJI2_MODEL_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    robot = load_robot_config(robot_id)
    root = ASSETS / "robots"
    assert resolve_robot_mjcf(robot).is_relative_to(root / "mjcf")
    if robot.mounted_hand_model:
        assert resolve_wuji2_right().is_relative_to(root / "mjcf")
    path, _ = compose_scene_mjcf(SceneSpec(robot_id=robot_id), tmp_path / "scene.xml")
    scene = ET.parse(path)
    meshes = scene.findall("asset/mesh[@file]")
    assert meshes
    for mesh in meshes:
        assert Path(mesh.attrib["file"]).resolve(strict=True).is_relative_to(root / "meshes")
    joints = {node.get("name") for node in scene.findall("worldbody//joint")}
    actuators = scene.findall("actuator/*")
    assert len(actuators) == robot.num_actuated_joints
    assert all(act.get("joint") in joints for act in actuators)


@pytest.mark.parametrize("prefix", [
    "assets/tools_and_scenes/meshes/hammer_nail/",
    "assets/tools_and_scenes/hammer_nail/",
])
def test_saved_hammer_paths_still_resolve(prefix):
    scene = HammerNailTask().build_episode(TrackId.TRACK4_LANGUAGE_ATOMIC, seed=7).scene
    for obj in scene.objects:
        assets, _ = build_object_element(obj)
        assert assets
        for part in obj.parts:
            if part.mesh_path:
                current_prefix = "assets/tools/meshes/hammer_nail/"
                assert part.mesh_path.startswith(current_prefix)
                part.mesh_path = prefix + part.mesh_path.removeprefix(current_prefix)
        legacy, _ = build_object_element(obj)
        assert [a.attrib for a in legacy] == [a.attrib for a in assets]


def test_hammer_preview_matches_task():
    from draft_scripts.build_hammer_meshes import build_preview

    xml = ASSETS / "tools/mjcf/hammer_nail.xml"
    assert ET.tostring(ET.parse(xml).getroot()) == ET.tostring(build_preview())


def test_mano_viewer_finds_bundled_parameters(monkeypatch, tmp_path):
    from scripts.vis_hoi import _find_mano_root

    monkeypatch.delenv("H2R_MANO_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)
    assert _find_mano_root(None, tmp_path) == ASSETS / "mano/meshes/models"
