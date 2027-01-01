"""Build a smooth ceramic shell over the mug's compound collision shapes."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh

from controller_bench.core.scene import build_object_element
from tracks.track4_language_atomic.mug import make_mug

ROOT = Path(__file__).resolve().parents[1] / "assets/tools"
MESH = ROOT / "meshes/mug"


def build():
    MESH.mkdir(parents=True, exist_ok=True)
    # Radius, height in mm. The underside leaves 3 mm for the brown foot.
    profile = [
        (0, -44),
        (37, -44),
        (37.7, -43.7),
        (38, -43),
        (38, 45),
        (37.73, 46),
        (37, 46.73),
        (36, 47),
        (35, 46.73),
        (34.27, 46),
        (34, 45),
        (34, -39),
        (33.6, -40.5),
        (32.5, -41.6),
        (31, -42),
        (0, -42),
    ]
    shell = trimesh.creation.revolve(np.array(profile) / 1000, sections=96)
    # A semicircular torus with its ends embedded into the wall.
    a = np.linspace(-0.05, np.pi + 0.05, 49)[:, None]
    t = np.linspace(0, 2 * np.pi, 25)[:-1]
    r = 0.03 + 0.005 * np.cos(t)
    points = np.stack(
        [0.038 + r * np.sin(a), np.broadcast_to(0.005 * np.sin(t), (49, 24)), r * np.cos(a)], axis=2
    )
    faces = []
    for i in range(48):
        for j in range(24):
            u, v = 24 * i + j, 24 * i + (j + 1) % 24
            faces.extend([(u, v, u + 24), (v, v + 24, u + 24)])
    for j in range(1, 23):
        faces.extend([(0, j, j + 1), (1152, 1152 + j + 1, 1152 + j)])
    handle = trimesh.Trimesh(points.reshape(-1, 3), faces)
    handle.fix_normals()
    assert handle.is_volume and shell.is_volume
    (shell + handle).export(MESH / "porcelain.stl")
    xml = ET.Element("mujoco", model="mug")
    ET.SubElement(xml, "compiler", angle="radian", meshdir="../meshes/mug")
    assets, body = build_object_element(make_mug(0, 0, inverted=False))
    for node in assets:
        node.set("file", Path(node.attrib["file"]).name)
    ET.SubElement(xml, "asset").extend(assets)
    ET.SubElement(xml, "worldbody").append(body)
    ET.indent(xml)
    (ROOT / "mjcf/mug.xml").write_text(ET.tostring(xml, encoding="unicode") + "\n")


if __name__ == "__main__":
    build()
