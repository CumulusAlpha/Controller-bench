"""Rebuild the utensil surfaces and preview MJCF. Drawing dimensions in mm."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1] / "assets/tools"
OUT = ROOT / "meshes/kitchen"


def loft(rings):
    points = np.asarray(rings)
    rows, n, _ = points.shape
    faces = []
    for i in range(rows - 1):
        for j in range(n):
            a, b = i * n + j, i * n + (j + 1) % n
            faces.extend([(a, b, b + n), (a, b + n, a + n)])
    last = (rows - 1) * n
    for j in range(1, n - 1):
        faces.extend([(0, j + 1, j), (last, last + j, last + j + 1)])
    mesh = trimesh.Trimesh(points.reshape(-1, 3) * 0.001, faces)
    mesh.fix_normals()
    return mesh


def along_x(rows, power=0.7):
    angle = np.arange(32) * np.pi / 16
    c, s = np.cos(angle), np.sin(angle)
    y, z = np.sign(c) * abs(c) ** power, np.sign(s) * abs(s) ** power
    return loft(
        [np.stack([np.full(32, x), width * y, h + thick * z], axis=1) for x, h, width, thick in rows]
    )


def save(name, mesh):
    assert mesh.is_volume, name
    mesh.export(OUT / (name + ".stl"))


def bottle_label():
    """Wrap the paper and print around the 32 mm barrel, preserving their frontal projection."""

    def strip(left, right, half_height, inner, outer, corner=0):
        # Each ring is a vertical cross section through the thin sheet.
        rings = []
        for y in np.linspace(left, right, int(np.ceil((right - left) / 0.5)) + 1):
            inset = max(0, corner - min(y - left, right - y))
            z = half_height - corner + np.sqrt(corner**2 - inset**2)
            back, front = np.sqrt(np.array([inner, outer]) ** 2 - y**2)
            rings.append([(back, y, -z), (front, y, -z), (front, y, z), (back, y, z)])
        return loft(rings)

    save("label", strip(-24, 24, 29, 31.94, 32.16, corner=2))
    bars = []
    for i, width in enumerate([1, 2, 1, 3, 1, 1, 2, 2, 1, 3, 2, 1, 1, 3, 2, 1]):
        y = (i - 7.5) * 2.55
        bars.append(strip(y - width * 0.32, y + width * 0.32, 24, 32.12, 32.28))
    save("barcode", trimesh.util.concatenate(bars))


def surfaces():
    save(
        "wood",
        along_x(
            [
                (-61, 0, 8, 8),
                (-59, 0, 11, 10),
                (-53, 0, 12, 11),
                (-15, 0, 11, 11),
                (32, 0, 14, 12),
                (55, 0, 14, 12),
                (61, 0, 12, 10),
                (65, 0, 8, 6),
                (66, 0, 3, 2),
            ]
        ),
    )
    save(
        "reader",
        along_x(
            [
                (-61, 111, 24, 14),
                (-57, 111, 29, 19),
                (-35, 112, 29, 20),
                (3, 113, 25, 19),
                (30, 112, 22, 17),
                (43, 110, 19, 13),
                (49, 110, 11, 8),
                (50, 110, 5, 3),
            ]
        ),
    )
    save(
        "rubber",
        along_x(
            [
                (-20, 9, 15, 6),
                (-16, 9, 17, 9),
                (-5, 9, 18, 9),
                (14, 10, 18, 9),
                (29, 12, 16, 8),
                (32, 12, 11, 4),
            ]
        ),
    )
    save(
        "bottle",
        trimesh.creation.revolve(
            np.array(
                [
                    (0, 0),
                    (27, 0),
                    (31, 2),
                    (32, 6),
                    (32, 18),
                    (31, 21),
                    (32, 24),
                    # Keep the upper groove clear of the label (64–122 mm).
                    (32, 124),
                    (31, 128),
                    (32, 132),
                    (32, 135),
                    (30, 142),
                    (26, 148),
                    (17, 155),
                    (14, 159),
                    (14, 171),
                    (0, 171),
                ]
            )
            * 0.001,
            sections=72,
        ),
    )
    bottle_label()


def preview():
    # Preview the loose utensils without loading a robot or a rendering backend.
    from controller_bench.core.scene import build_object_element
    from controller_bench.core.taxonomy import TrackId
    from controller_bench.tasks.bottle_scanning import BottleScanningTask
    from controller_bench.tasks.pot_transport import PotTransportTask

    root = ET.Element("mujoco", model="utensils")
    ET.SubElement(root, "compiler", angle="radian", meshdir="../meshes/kitchen")
    assets = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "geom", type="plane", size="1 1 .01")
    for task, y in ((PotTransportTask(), -0.16), (BottleScanningTask(), 0.32)):
        for obj in task.build_episode(TrackId.TRACK5_FUNCTIONAL, seed=7).scene.objects:
            obj.initial_pose.pos[1] += y
            nodes, body = build_object_element(obj)
            for mesh in nodes:
                mesh.set("file", Path(mesh.get("file")).name)
                assets.append(mesh)
            world.append(body)
    ET.indent(root)
    ET.ElementTree(root).write(ROOT / "mjcf/kitchen_utensils.xml", encoding="unicode")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    surfaces()
    preview()
