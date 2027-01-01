"""Generate the small soft-face mallet's visual meshes and a standalone MJCF preview. Profiles are in millimetres."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh

OUTPUT = Path(__file__).resolve().parents[1] / "assets/tools/meshes/hammer_nail"


def profile(name, rings, *, along_x=False, power=1.0):
    count = 48
    angles = np.arange(count) * (2 * np.pi / count)
    circle = np.column_stack((np.cos(angles), np.sin(angles)))
    outline = np.sign(circle) * abs(circle) ** power
    vertices, faces = [], []
    for i, (height, radius) in enumerate(rings):
        vertices.extend([u * radius, v * radius, height] for u, v in outline)
        if i:
            for j in range(count):
                a = (i - 1) * count + j
                b = (i - 1) * count + (j + 1) % count
                faces.extend([(a, b, a + count), (a + count, b, b + count)])
    end = len(vertices) - count
    for j in range(1, count - 1):
        faces.extend([(0, j + 1, j), (end, end + j, end + j + 1)])
    xyz = np.array(vertices) * 0.001
    if along_x:
        xyz = xyz[:, [2, 0, 1]]
    mesh = trimesh.Trimesh(vertices=xyz, faces=faces)
    assert mesh.is_volume
    mesh.export(OUTPUT / f"{name}.stl")


def build_preview() -> ET.Element:
    """Export the task's workbench and objects without the robot or controller."""
    from controller_bench.core.scene import (
        build_background_elements,
        build_object_element,
    )
    from controller_bench.core.taxonomy import TrackId
    from tracks.track4_language_atomic.tasks.hammer_nail import HammerNailTask

    scene = HammerNailTask().build_episode(TrackId.TRACK4_LANGUAGE_ATOMIC, seed=7).scene
    root = ET.Element("mujoco", model="hammer_nail")
    ET.SubElement(root, "compiler", angle="radian", meshdir="../meshes/hammer_nail")
    assets = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    background, props = build_background_elements(scene.background)
    for node in background:
        if node.tag == "texture":
            node.set("file", "../textures/" + Path(node.attrib["file"]).name)
    assets.extend(background)
    world.extend(props)
    for obj in scene.objects:
        meshes, body = build_object_element(obj)
        for mesh in meshes:
            mesh.set("file", str(Path(mesh.attrib["file"]).relative_to(OUTPUT)))
        assets.extend(meshes)
        world.append(body)
    ET.indent(root)
    return root


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    grip = [(-90, 10), (-78, 11), (-70, 13), (-65, 14)]
    for x in range(-60, 63, 6):
        grip.extend([(x - 1, 14), (x, 13.4), (x + 1, 14)])
    grip.extend([(68, 14), (76, 14), (85, 15), (89, 14), (90, 12)])
    profile("grip", grip, along_x=True, power=0.50)
    profile(
        "head",
        [
            (-30, 17),
            (-28, 19),
            (-22, 19),
            (-18, 20),
            (18, 20),
            (22, 19),
            (28, 19),
            (30, 17),
        ],
        power=0.44,
    )
    profile("pad", [(-6, 21), (-5, 22.8), (-3, 23), (3, 23), (5, 22.8), (6, 21)])
    profile("cap", [(-3, 10.5), (-2, 12), (1.8, 12), (3, 10.8)])
    preview = OUTPUT.parents[1] / "mjcf/hammer_nail.xml"
    preview.parent.mkdir(parents=True, exist_ok=True)
    preview.write_text(ET.tostring(build_preview(), encoding="unicode") + "\n", encoding="utf-8")
