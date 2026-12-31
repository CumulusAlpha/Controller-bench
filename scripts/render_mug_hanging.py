"""Render a pose-only approach and the measured Motrix release in one silent CheckSuccess clip."""

import json
import os
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco as mj

INK = "#152b29"
IVORY = "#fff9ed"
DIM = "#acc3be"
MINT = "#81ebbf"
SAND = "#f6bd7d"
RULE = "#385450"
W, H = 1080, 900


def load(path):
    root = ET.parse(path).getroot()
    world = root.find("worldbody")
    for g in world.iter("geom"):
        if g.get("mesh", "").startswith("wuji2:") and g.get("group") != "1":
            g.set("rgba", "0 0 0 0")
    for m in root.findall("asset/material"):
        if m.get("name") == "daylight":
            m.set("emission", ".36")
        if m.get("name") == "walnut":
            m.set("specular", ".09")
    world.find("geom[@name='bench_floor']").set("rgba", ".78 .735 .65 1")
    ET.SubElement(
        world,
        "light",
        pos=".98 1.0 1.45",
        dir="-.65 -.28 -1",
        diffuse=".59 .55 .49",
        specular=".19 .18 .14",
        cutoff="58",
        exponent="1",
        castshadow="true",
    )
    ET.SubElement(
        world,
        "light",
        pos="-.65 .95 1.3",
        dir=".45 -.35 -1",
        diffuse=".26 .27 .28",
        specular=".12 .12 .12",
        castshadow="false",
    )
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    m.vis.global_.offwidth = W
    m.vis.global_.offheight = H
    m.vis.global_.fovy = 34
    m.vis.quality.shadowsize = 4096
    m.vis.quality.offsamples = 4
    m.vis.map.znear = 0.003
    m.vis.map.zfar = 50
    m.vis.headlight.ambient[:] = 0.43
    m.vis.headlight.diffuse[:] = 0.28
    return m


@lru_cache(None)
def font(size, bold):
    prefix = os.getenv("CBENCH_CJK_FONT_DIR", "/usr/share/fonts/opentype/noto")
    return ImageFont.truetype(
        str(Path(prefix) / ("NotoSansCJK-" + ("Bold" if bold else "Regular") + ".ttc")), size, index=2
    )


def panel(img, phase, ep, sample=None):
    canvas = Image.new("RGB", (1600, H), INK)
    canvas.paste(img)
    draw = ImageDraw.Draw(canvas)

    def text(x, y, label, size, color=IVORY, bold=False, anchor="lm"):
        draw.text((x, y), label, font=font(size, bold), fill=color, anchor=anchor)

    a, b = W + 40, 1560
    p = ep["prompt"]["functional_checker_params"]
    live = sample is not None
    done = live and sample["success"]
    held = sample["held"] if live else 0
    color = MINT if held else SAND
    text(a, 52, "T4.3   /   MUG HANGING", 21, SAND, True)
    text(a, 112, "CheckSuccess", 42, IVORY, True)
    text(
        b,
        113,
        ("通过" if done else "稳定中" if held else "检测中") if live else "待释放",
        26,
        color,
        True,
        "rm",
    )
    draw.line((a, 161, b, 161), fill=RULE, width=2)

    def row(y, name, value, ok):
        fill = DIM if not live else MINT if ok else SAND
        draw.ellipse((a, y - 5, a + 10, y + 5), fill=fill)
        text(a + 27, y, name, 24)
        text(b, y, value if live else "—", 23, fill, True, "rm")

    f = sample or {}
    threaded = f.get("peg_index", 0) > 0
    contact = threaded and f["peg_index"] == f["support_index"] and f["other_support_clear"]
    gap = f.get("clearance_m", 0)
    row(215, "分枝穿过杯柄", f"{1000 * f['insertion_m']:.1f} mm" if threaded else "未穿过", threaded)
    row(279, "同一分枝接触杯柄", "已接触" if contact else "未确认", contact)
    row(
        343,
        "整杯离开桌面",
        "已离桌" if gap >= p["min_clearance_m"] else "未离桌",
        gap >= p["min_clearance_m"],
    )
    row(407, "机械手与杯子分离", "已分离" if f.get("robot_clear") else "有接触", f.get("robot_clear"))
    draw.line((a, 453, b, 453), fill=RULE, width=2)
    for y, key, title, unit, scale in [
        (496, "speed_m_s", "线速度", "mm/s", 1000),
        (582, "spin_rad_s", "角速度", "rad/s", 1),
    ]:
        lim = p["max_" + key] * scale
        v = f[key] * scale if live else None
        text(a, y, title, 24)
        text(a, y + 33, f"≤ {lim:g} {unit}", 19, DIM)
        value = f"{v:.2f} {unit}" if live else "—"
        text(b, y + 12, value, 25, DIM if not live else MINT if v <= lim else SAND, True, "rm")
    draw.line((a, 653, b, 653), fill=RULE, width=2)
    steps = ep["goals"][0]["hold_steps"]
    text(a, 702, "连续稳定", 26, IVORY, True)
    text(b, 702, f"{held} / {steps} 步", 28, color, True, "rm")
    for i in range(steps):
        x = a + round((b - a) * i / steps)
        draw.rounded_rectangle((x, 745, x + 12, 771), radius=3, fill=MINT if i < held else RULE)
    text(a, 818, "连续满足全部条件 0.50 秒", 21, DIM)
    text(
        a,
        859,
        f"Motrix   /   第 {f['step']} 步   ·   {f['time_s']:.2f} s" if live else "移动演示期间不计分",
        20,
        color,
    )
    draw.rectangle((0, 820, W - 1, 899), fill="#f5ecdc")
    text(33, 858, "马克杯挂架", 28, INK, True)
    text(W - 33, 858, phase, 23, INK, True, "rm")
    return np.asarray(canvas)


def render(out):
    ep = json.loads((out / "dataset.json").read_text())["episodes"][0]
    info = json.loads((out / "release_check.json").read_text())
    trace = json.loads((out / "trace.json").read_text())
    approach = np.load(out / "approach.npy")
    model = load(out / "scene.xml")
    data = mj.MjData(model)
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    cam = mj.MjvCamera()
    peg = next(g for g in ep["prompt"]["functional_checker_params"]["pegs"] if g["name"] == info["branch"])
    left = peg["tip"][0] < peg["root"][0]
    center = [0.022 if left else 0.132, 0.575, peg["root"][2] - 0.004]
    wide = ([0, 0.375, -0.085], 4.13, -18, -56)
    medium = ([-0.03 if left else 0.02, 0.575, 0.18], 0.97 if left else 1.16, -14, -58)
    detail = (center, 0.405, -12, -45 if left else -132)
    kwargs = dict(
        fps=50,
        codec="libx264",
        quality=8,
        macro_block_size=2,
        output_params=["-movflags", "+faststart", "-threads", "4"],
    )
    with (
        mj.Renderer(model, height=H, width=W) as renderer,
        imageio.get_writer(out / "mug_hanging_checksuccess.mp4", **kwargs) as movie,
    ):

        def view(q, angle):
            data.qpos[:] = q
            mj.mj_forward(model, data)
            cam.lookat[:], cam.distance, cam.elevation, cam.azimuth = angle
            renderer.update_scene(data, camera=cam, scene_option=opt)
            return Image.fromarray(renderer.render().copy())

        def write(frame, n):
            for _ in range(n):
                movie.append_data(frame)

        start = view(approach[0], wide)
        start.save(out / "kitchen.jpg", quality=95)
        write(panel(start, "场景预览   /   UR5e  +  Wuji Hand 2.2", ep), 60)
        for i, q in enumerate(approach):
            t = np.clip((i - 98) / 87, 0, 1)
            t = t * t * (3 - 2 * t)
            target = np.array(center)
            target[0] += (-0.057 if left else 0.057) * (1 - t)
            angle = (
                np.array(medium[0]) * (1 - t) + target * t,
                *[x + (y - x) * t for x, y in zip(medium[1:], detail[1:])],
            )
            stage = "提起杯子" if i < 57 else "对准分枝" if i < 134 else "将分枝穿入杯柄"
            frame = panel(view(q, angle), "轨迹演示   /   " + stage, ep)
            if i in [0, 103, 156, 200]:
                Image.fromarray(frame).save(out / f"approach_{i}.jpg", quality=94)
            write(frame, 1)
        for f in trace:
            if f["success"]:
                phase = "物理验证   /   挂杯成功"
            elif f["held"]:
                phase = "物理验证   /   连续计时"
            else:
                phase = "物理验证   /   自由摆动"
            frame = panel(view(f["qpos"], detail), phase + "   ·   0.5×", ep, f)
            if f["step"] in (1, 8, 34) or f["held"] in (1, 15) or f["success"]:
                Image.fromarray(frame).save(out / f"check_{f['step']}.jpg", quality=95)
            write(frame, 2)
        write(frame, 80)
        last = view(trace[-1]["qpos"], medium)
        last.save(out / "hanging.jpg", quality=95)
