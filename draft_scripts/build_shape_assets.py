"""Generate the four recessed wooden cells, perforated pieces and the living room in metres."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1] / "assets/tools"
DIR = ROOT / "meshes/shape_placement"
DIR.mkdir(exist_ok=True, parents=True)
Z = 0.76
DEPTH = 0.014
HEIGHT = 0.032
R = 0.075
WHITE = ".96 .96 .95"
OAK = ".87 .665 .415"
DARK = ".33 .19 .106"
BLACK = ".05 .063 .079"
root = ET.Element("mujoco", model="shape_placement_home")
ET.SubElement(root, "compiler", angle="radian", meshdir="../meshes/shape_placement")
assets = ET.SubElement(root, "asset")
world = ET.SubElement(root, "worldbody")


def fmt(a):
    return " ".join(f"{v:.9g}" for v in a)


def geom(name, xyz, size, color, shape="box", solid=False, **kw):
    args = {"name": name, "type": shape, "pos": fmt(xyz), "rgba": color + " 1"}
    if size:
        args["size"] = fmt(size)
    if not solid:
        args.update(contype="0", conaffinity="0")
    else:
        args.update(friction=".24 .0003 .00001", solref=".004 1")
    return ET.SubElement(world, "geom", **args, **kw)


def poly(n, radius, phase=0):
    a = np.arange(n) * 2 * np.pi / n + phase
    return np.array([np.cos(a), np.sin(a)]).T * np.asarray(radius).reshape(-1, 1)


def offset(p, delta):
    edges = np.roll(p, -1, axis=0) - p
    n = edges[:, [1, 0]] * [1, -1] / np.linalg.norm(edges, axis=1)[:, None]
    return p + delta * np.array([np.linalg.solve([a, b], [1, 1]) for a, b in zip(np.roll(n, 1, axis=0), n)])


def radial(p, d):
    for a, b in zip(p, np.roll(p, -1, axis=0)):
        m = np.stack((a, b)).T
        weights = np.linalg.solve(m, d)
        if weights.min() > -1e-7:
            return d / sum(weights)
    raise ValueError(d)


def split(outer, inner):
    # Both outlines are star-shaped w.r.t. the origin. Each angular interval is a convex prism.
    angles = sorted({round(np.arctan2(y, x), 10) for x, y in np.vstack((outer, inner))})
    dirs = np.array([[np.cos(a), np.sin(a)] for a in angles])
    a, b = ([radial(p, d) for d in dirs] for p in (outer, inner))
    return [np.array([a[i - 1], a[i], b[i], b[i - 1]]) for i in range(len(a))]


def prism(name, quad, h):
    vertices = np.array([[x, y, z] for z in [0, h] for x, y in quad])
    mesh = trimesh.convex.convex_hull(vertices)
    mesh.export(DIR / (name + ".stl"))
    return mesh.volume


def ring(name, outer, inner, h, bevel):
    # One seamless visual skin with a chamfer along both top edges.
    angles = sorted(
        {
            round(np.arctan2(y, x), 10)
            for x, y in np.vstack((outer, inner, offset(outer, -bevel), offset(inner, bevel)))
        }
    )
    dirs = np.array([[np.cos(a), np.sin(a)] for a in angles])
    n = len(dirs)
    verts = []
    faces = []
    for k, (p, z) in enumerate(
        [
            (outer, 0),
            (outer, h - bevel),
            (offset(outer, -bevel), h),
            (offset(inner, bevel), h),
            (inner, h - bevel),
            (inner, 0),
        ]
    ):
        verts.extend([[*radial(p, d), z] for d in dirs])
        for i in range(n):
            a = k * n + i
            b = k * n + (i + 1) % n
            c = (b + n) % (6 * n)
            e = (a + n) % (6 * n)
            faces.extend([[a, b, c], [a, c, e]])
    mesh = trimesh.Trimesh(verts, faces, process=False)
    assert mesh.is_volume
    mesh.export(DIR / (name + ".stl"))


def board():
    # Positions are on the floor of each recess. Cell faces sit flush with the table.
    floor = Z - DEPTH
    geom("slot_floor", [0, 0.08, floor - 0.013], [0.15, 0.15, 0.013], DARK, solid=True)
    square = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * R
    cross = (
        np.array(
            [
                [42, 20],
                [20, 20],
                [20, 42],
                [-20, 42],
                [-20, 20],
                [-42, 20],
                [-42, -20],
                [-20, -20],
                [-20, -42],
                [20, -42],
                [20, -20],
                [42, -20],
            ]
        )
        * 0.001
    )
    cells = {}
    for name, side, row, p, color in [
        ("star", -1, 1, poly(10, [0.049, 0.027] * 5, np.pi / 2), [1, 0.69, 0.025]),
        ("triangle", 1, 1, poly(3, 0.051, np.pi / 2), [0.04, 0.42, 0.94]),
        ("cross", -1, -1, cross, [0.065, 0.71, 0.36]),
        ("hexagon", 1, -1, poly(6, 0.043, np.pi / 6), [0.955, 0.125, 0.108]),
    ]:
        hole = offset(p, 0.007)
        center = [side * R, 0.08 + row * R, floor]
        for i, quad in enumerate(split(square, hole)):
            key = f"rim_{name}_{i}"
            prism(key, quad, DEPTH)
            ET.SubElement(assets, "mesh", name=key, file=key + ".stl")
            geom(key, center, None, OAK, "mesh", True, mesh=key, group="3").set("rgba", "0 0 0 0")
        key = "tile_" + name
        ring(key, square, hole, DEPTH, 0.00085)
        ET.SubElement(assets, "mesh", name=key, file=key + ".stl")
        geom(key, center, None, OAK, "mesh", mesh=key)
        bore = poly(12, 0.0145, np.pi / 12)
        ring(name, p, bore, HEIGHT, 0.00135)
        parts = {}
        for i, quad in enumerate(split(p, bore)):
            key = f"{name}_{i}"
            parts[key] = prism(key, quad, HEIGHT)
        cells[name] = {
            "center": center,
            "outline": p.tolist(),
            "slot": hole.tolist(),
            "color": color,
            "parts": {k: v / sum(parts.values()) for k, v in parts.items()},
        }
    (DIR / "pieces.json").write_text(json.dumps({"height": HEIGHT, "depth": DEPTH, "cells": cells}, indent=2))


def room():
    for s in [-1, 1]:
        geom(f"table_side_{s}", [s * 0.42, 0.08, Z - 0.02], [0.27, 0.51, 0.02], WHITE, solid=True)
        geom(f"table_end_{s}", [0, 0.08 + s * 0.33, Z - 0.02], [0.15, 0.18, 0.02], WHITE, solid=True)
        for t in [-1, 1]:
            geom(f"leg_{s}_{t}", [s * 0.617, 0.08 + t * 0.439, 0.36], [0.032, 0.032, 0.36], WHITE, solid=True)
            geom(f"foot_{s}_{t}", [s * 0.617, 0.08 + t * 0.439, 0.012], [0.033, 0.033, 0.012], DARK)
            geom(f"trim_{s}_{t}", [s * 0.617, 0.08 + t * 0.439, 0.66], [0.033, 0.033, 0.009], OAK)
    for i in range(36):
        geom(
            f"plank_{i}",
            [0, (i - 18) * 0.165, -0.014],
            [3, 0.082, 0.014],
            [".63 .45 .32", ".68 .50 .36", ".72 .54 .40", ".67 .47 .33"][i % 4],
        )
    geom("rug", [0, 0.07, 0.002], [1.05, 0.775, 0.002], ".38 .51 .52")
    geom("rug_panel", [0, 0.07, 0.005], [1, 0.725, 0.001], ".65 .73 .7")
    geom("wall", [0, 1.75, 1.45], [3, 0.04, 1.45], ".88 .85 .78")
    geom("skirting", [0, 1.69, 0.055], [3, 0.02, 0.055], WHITE)
    geom("console", [0, 1.44, 0.33], [1, 0.2, 0.24], ".57 .36 .205")
    geom("counter", [0, 1.44, 0.59], [1.025, 0.22, 0.02], OAK)
    for j in range(4):
        x = (j - 1.5) * 0.496
        geom(f"door{j}", [x, 1.235, 0.334], [0.244, 0.012, 0.225], ".76 .545 .345")
        geom(f"pull{j}", [x, 1.216, 0.47], [0.064, 0.008, 0.008], DARK)
        geom(f"peg{j}", [x, 1.33, 0.05], [0.03, 0.03, 0.05], DARK)
    geom("tv_frame", [0, 1.49, 1.126], [0.693, 0.027, 0.398], BLACK)
    geom("tv_screen", [0, 1.46, 1.13], [0.68, 0.005, 0.379], ".075 .12 .16")
    geom("tv_led", [0.626, 1.457, 0.739], [0.008, 0.005, 0.002], ".35 .93 .85")
    for s in [-1, 1]:
        geom(f"tv_stand{s}", [s * 0.485, 1.46, 0.674], [0.018, 0.021, 0.064], BLACK)
        geom(f"tv_foot{s}", [s * 0.485, 1.43, 0.618], [0.081, 0.112, 0.008], BLACK)
    for j, col in enumerate([".21 .35 .38", WHITE, ".87 .41 .15"]):
        geom(f"book{j}", [0.83, 1.39, 0.635 + j * 0.05], [0.11, 0.085, 0.024], col, euler=f"0 0 {j * 0.06}")
    for j, (x, y, z, k) in enumerate([(-0.84, 1.396, 0.61, 0.34), (1.34, 1.29, 0, 1.1)]):
        geom(f"pot{j}", [x, y, z + 0.158 * k], [0.154 * k, 0.158 * k], ".79 .443 .31", "cylinder")
        geom(f"soil{j}", [x, y, z + 0.323 * k], [0.146 * k, 0.008 * k], DARK, "cylinder")
        for i in range(13):
            a = i * 2.4
            l = 0.11 + 0.095 * np.sin(i) ** 2
            h = 0.51 + 0.036 * (i % 5)
            geom(
                f"leaf{j}_{i}",
                [x + k * l * np.cos(a), y + k * l * np.sin(a), z + h * k],
                [k * 0.063, k * 0.037, k * 0.27],
                [".15 .368 .238", ".28 .52 .29", ".09 .31 .25"][i % 3],
                "ellipsoid",
                axisangle=fmt([-np.sin(a), np.cos(a), 0, 0.48 + 0.06 * (i % 5)]),
            )
    for i in range(17):
        geom(f"slat{i}", [-1.65 + i * 0.042, 1.69, 1.35], [0.015, 0.018, 1.35], ".75 .55 .36")


if __name__ == "__main__":
    room()
    board()
    ET.indent(root)
    ET.ElementTree(root).write(ROOT / "mjcf/shape_placement.xml")
