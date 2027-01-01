"""Show two views of the same scored Motrix trajectory. No simulation steps here."""

import argparse
import json
import os
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import imageio.v2 as imageio
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@lru_cache
def font(size, bold):
    weight = "Bold" if bold else "Regular"
    return ImageFont.truetype(f"NotoSansCJK-{weight}.ttc", size, index=2)


def overlay(frame, key, row, result):
    m = row["metrics"]
    canvas = Image.new("RGB", (1280, 720), "#101e2c")
    canvas.paste(frame, (0, 80))
    draw = ImageDraw.Draw(canvas)

    def text(x, y, value, size, color="#f2f7fc", bold=False):
        draw.text((x, y), value, font=font(size, bold), fill=color, anchor="lm")

    initial = row["step"] == 0
    status = (
        "初态展示 · 不计分"
        if initial
        else (
            "判据通过"
            if row["success"]
            else "稳定判定中"
            if row["held"]
            else "判据检测中"
        )
    )
    if not row["success"] and row["step"] == result["steps"]:
        status = "未通过"
    tint = "#5ce3c5" if row["success"] else "#ffc278"
    mode = "物体引导诊断" if result["diagnostic_only"] else "静置对照"
    text(32, 37, "钥匙开锁" if key else "螺丝刀拧螺丝", 32, bold=True)
    text(
        302,
        39,
        f"{mode}    /    MOTRIX    /    SEED {result['seed']}",
        18,
        "#a5bdcf",
    )
    text(875, 38, f"{row['time_s']:.2f} s", 23)
    text(1032, 37, status, 24, tint, True)
    draw.rectangle((638, 80, 641, 560), fill="#101e2c")
    for x, label in [
        (24, "工具全景"),
        (
            664,
            ("钥匙特写" if row["time_s"] < 2.2 else "锁芯特写") if key else "螺丝特写",
        ),
    ]:
        draw.rounded_rectangle((x, 100, x + 118, 138), radius=6, fill="#182c40")
        text(x + 18, 117, label, 20)
    text(
        32,
        591,
        "锁芯净转角   85° – 95°" if key else "螺丝净转角   ≥ 180°",
        19,
        "#acc5d6",
    )
    text(32, 645, f"{round(m['turn_deg'], 1) or 0.0:.1f}°", 34, bold=True)
    text(337, 591, "钥匙插入   ≥ 20 mm" if key else "下沉深度   ≥ 2 mm", 19, "#acc5d6")
    value = round(m["insertion_mm" if key else "depth_mm"], 2) or 0.0
    text(
        337, 645, "尚未插入" if key and value <= 0 else f"{value:.2f} mm", 32, bold=True
    )
    text(642, 591, "角速度   ≤ 0.25 rad/s", 19, "#acc5d6")
    text(642, 645, f"{m['speed_rad_s']:.3f} rad/s", 30, bold=True)
    text(947, 591, "连续稳定   ≥ 0.50 s", 19, "#acc5d6")
    held = max(row["held"] - 1, 0) * 0.02
    text(947, 645, f"{held:.2f} s", 32, tint, True)
    draw.rectangle((948, 682, 1240, 688), fill="#294459")
    if held:
        draw.rectangle(
            (948, 682, 948 + round(292 * min(1, held / 0.5)), 688), fill=tint
        )
    return canvas


def studio(path):
    xml = ET.parse(path)
    # Only the visual replay uses MuJoCo. Motrix has baked the SDF on load.
    for geom in xml.findall(".//geom[@type='sdf']"):
        geom.set("type", "mesh")
    ET.SubElement(
        xml.find("asset"),
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1=".24 .36 .48",
        rgb2=".74 .82 .88",
        width="512",
        height="512",
    )
    for direction, color in [
        ("-.45 .3 -1", ".58 .55 .51"),
        (".5 -.7 -.2", ".34 .39 .47"),
    ]:
        ET.SubElement(
            xml.find("worldbody"),
            "light",
            dir=direction,
            pos=".36 .14 .92",
            directional="false" if direction.startswith("-") else "true",
            cutoff="38",
            diffuse=color,
            specular=".3 .3 .3",
            castshadow="true" if direction.startswith("-") else "false",
        )
    model = mj.MjModel.from_xml_string(ET.tostring(xml.getroot(), encoding="unicode"))
    model.vis.global_.offwidth = 960
    model.vis.global_.offheight = 720
    model.vis.map.znear = 0.014
    model.vis.headlight.ambient[:] = 0.42
    model.vis.headlight.diffuse[:] = 0.42
    model.vis.headlight.specular[:] = 0.18
    model.vis.quality.shadowsize = 4096
    model.stat.center[:] = [0, 0.38, 0.18]
    model.stat.extent = 0.65
    model.vis.map.shadowscale = 0.8
    model.vis.map.shadowclip = 2
    model.vis.map.zfar = 4
    for i, material in enumerate(model.geom_matid):
        if material == model.material("matte_black").id:
            model.geom_rgba[i, :3] = [0.095, 0.125, 0.16]
    model.geom_rgba[model.geom("bench_floor").id, :3] = [0.48, 0.54, 0.60]
    model.geom_rgba[model.geom("bench_table").id, :3] = [0.32, 0.39, 0.44]
    return model


def render(out, preview=False):
    report = out / "release_check.json"
    result = json.loads(
        (report if report.exists() else out / "result.json").read_text()
    )
    trace = json.loads((out / "trace.json").read_text())
    task = result["task_id"]
    key = task == "key_unlocking"
    model = studio(out / "scene.xml")
    data = mj.MjData(model)
    if len(trace) != result["steps"] + 1 or trace[-1]["success"] != result["success"]:
        raise ValueError("Score and replay do not match")
    # Only exclude the hand in the diagnostic view. Preserve the exact
    # contact-driven motion, including all steps before the hold starts.
    start = model.body("r_mount").geomadr[0]
    end = model.body("key" if key else "driver").geomadr[0]
    model.geom_group[start:end] = 5
    hidden = mj.MjvOption()
    hidden.geomgroup[5] = 0
    camera = mj.MjvCamera()
    mj.mjv_defaultCamera(camera)

    def view(renderer, settings, options):
        center, distance, elevation, azimuth = settings
        camera.lookat[:] = center
        camera.distance = distance
        camera.elevation = elevation
        camera.azimuth = azimuth
        renderer.update_scene(data, camera=camera, scene_option=options)
        return Image.fromarray(renderer.render())

    if key:
        wide = ([0.018, 0.33, 0.067], 0.235, -31, 112)
        key_id = model.body("key").id
    else:
        wide = ([0, 0.38, 0.114], 0.30, -26, 65)
        close = ([0, 0.38, 0.044], 0.044, -23, 54)
        # Show the same seated blade from its broad face through to the edge.
        data.qpos[:] = trace[0]["qpos"]
        mj.mj_forward(model, data)
        driver = data.body("driver")
        axis = driver.xmat.reshape(3, 3)[:, 0]
        yaw = np.degrees(np.arctan2(axis[1], axis[0]))
        center = driver.xpos + [0, 0, 0.003]
        profiles = Image.new("RGB", (1208, 520), "#101e2c")
        with mj.Renderer(model, height=520, width=400) as r:
            for i, angle in enumerate((90, 135, 180)):
                settings = (center, 0.041, -15, yaw + angle)
                profiles.paste(view(r, settings, hidden), (404 * i, 0))
        profiles.save(out / "blade_profiles.png")
    label = "checksuccess" if result["diagnostic_only"] else "idle"
    basename = out / f"{task}_{label}"
    indices = [0, 80, len(trace) // 2, len(trace) - 1] if preview else range(len(trace))
    with mj.Renderer(model, height=480, width=640) as r:
        writer = (
            None
            if preview
            else imageio.get_writer(
                basename.with_suffix(".mp4"), fps=50, codec="libx264", quality=8
            )
        )
        try:
            for i in indices:
                row = trace[i]
                data.qpos[:] = row["qpos"]
                mj.mj_forward(model, data)
                if key:
                    k = np.clip((row["time_s"] - 1.45) / 1.55, 0, 1)
                    k = k * k * (3 - 2 * k)
                    center = (
                        data.xpos[key_id]
                        + data.xmat[key_id].reshape(3, 3)[:, 2] * 0.026
                    )
                    close = (
                        center * (1 - k) + k * np.array([0, 0.35, 0.079]),
                        0.082 - 0.010 * k,
                        -60 + 37 * k,
                        85 + 55 * k,
                    )
                pair = Image.new("RGB", (1280, 480))
                pair.paste(view(r, wide, hidden))
                pair.paste(view(r, close, hidden), (640, 0))
                frame = overlay(pair, key, row, result)
                if preview:
                    frame.save(out / f"{label}_{i}.png")
                if i == len(trace) - 1:
                    frame.save(basename.with_suffix(".png"))
                if writer:
                    repeat = 30 if i == 0 else 51 if i == len(trace) - 1 else 1
                    for _ in range(repeat):
                        writer.append_data(np.asarray(frame))
        finally:
            if writer:
                writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    render(args.out, args.preview)
