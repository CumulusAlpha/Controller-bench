"""Render the saved approach and Motrix trace with MuJoCo, without re-simulating them."""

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

W, H = 1100, 814
BG = "#102535"
INK = "#F1F7FA"
DIM = "#ACC6D4"
RULE = "#2A485B"
TEAL = "#66E4C9"
ORANGE = "#FFAE66"


def model_for_video(path):
    root = ET.parse(path).getroot()
    world = root.find("worldbody")
    for g in world.iter("geom"):
        if g.get("mesh", "").startswith("wuji2:") and g.get("group") != "1":
            g.set("rgba", "0 0 0 0")
    world.find("geom[@name='bench_floor']").set("rgba", ".50 .61 .68 1")
    ET.SubElement(
        world,
        "light",
        pos=".95 -.07 2.15",
        dir="-.72 .45 -1",
        diffuse=".50 .49 .46",
        specular=".25 .25 .24",
        cutoff="65",
        exponent="1",
        castshadow="true",
    )
    ET.SubElement(
        world,
        "light",
        pos="-.85 .98 2",
        dir=".5 -.36 -1",
        diffuse=".24 .28 .32",
        specular=".16 .18 .2",
        castshadow="false",
    )
    # A narrow specular highlight keeps the transparent wall visible on the light bench.
    ET.SubElement(root.find("asset"), "material", name="clear_pp", specular="1", shininess=".82")
    world.find(".//geom[@name='tube_body_visual']").set("material", "clear_pp")
    ET.SubElement(
        world,
        "light",
        pos=".56 .39 .70",
        dir="-1 .36 .41",
        specular="1.0 1.0 1.0",
        diffuse="0 0 0",
        castshadow="false",
        cutoff="24",
        exponent="1",
    )
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    m.vis.global_.offwidth = W
    m.vis.global_.offheight = H
    m.vis.global_.fovy = 34
    m.vis.quality.shadowsize = 4096
    m.vis.quality.offsamples = 4
    m.vis.map.znear = 0.001
    m.vis.map.zfar = 50
    m.vis.headlight.ambient[:] = 0.42
    m.vis.headlight.diffuse[:] = 0.21
    return m


@lru_cache(None)
def font(size, bold):
    folder = Path(os.getenv("CBENCH_CJK_FONT_DIR", "/usr/share/fonts/opentype/noto"))
    return ImageFont.truetype(
        str(folder / ("NotoSansCJK-" + ("Bold" if bold else "Regular") + ".ttc")), size, index=2
    )


def panel(img, phase, ep, sample=None):
    frame = Image.new("RGB", (1600, 900), BG)
    frame.paste(img)
    d = ImageDraw.Draw(frame)

    def text(x, y, label, size=23, fill=INK, bold=False, anchor="lm"):
        d.text((x, y), label, font=font(size, bold), fill=fill, anchor=anchor)

    a, b = W + 36, 1564
    f = sample or {}
    p = ep["prompt"]["functional_checker_params"]
    held = f.get("held", 0)
    text(a, 47, "TRACK  5    /    TUBE INSERT", 20, TEAL, True)
    text(a, 107, "CheckSuccess", 40, INK, True)
    status = "通过" if f.get("success") else "稳定中" if held else "检测中" if f else "待验证"
    text(b, 110, status, 24, TEAL if held else ORANGE, True, "rm")
    d.line((a, 153, b, 153), fill=RULE, width=2)
    text(a, 191, "目标大孔", 23, INK, True)
    text(b, 191, f"第 {p['row']} 排    第 {p['column']} 列", 23, ORANGE, True, "rm")
    for row in (1, 2):
        y = 311 if row == 1 else 256
        text(a, y, "近  1" if row == 1 else "远  2", 18, DIM)
        for col in range(1, 6):
            x = a + 94 + (col - 1) * 76
            on = (row, col) == (p["row"], p["column"])
            d.ellipse((x - 21, y - 21, x + 21, y + 21), fill=ORANGE if on else RULE)
            text(x, y - 1, str(col), 19, BG if on else INK, True, "mm")
    text(a, 366, "从底座向前看，按从左到右的顺序数列", 19, DIM)
    d.line((a, 401, b, 401), fill=RULE, width=2)

    def line(y, title, value, ok):
        color = (TEAL if ok else ORANGE) if f else DIM
        d.ellipse((a, y - 5, a + 10, y + 5), fill=color)
        text(a + 25, y, title, 22)
        text(b, y, value if f else "—", 22, color, True, "rm")

    line(443, "管身对准指定孔", "已对准" if f.get("fits_slot") else "未对准", f.get("fits_slot"))
    line(499, "管底接触底板", "已接触" if f.get("bottom_contact") else "未接触", f.get("bottom_contact"))
    for y, k, label, factor, unit in [
        (555, "tilt_rad", "倾角", 180 / np.pi, "°"),
        (611, "speed_m_s", "线速度", 1000, " mm/s"),
        (667, "spin_rad_s", "角速度", 1, " rad/s"),
    ]:
        v = f.get(k, 0) * factor
        lim = p["max_" + k] * factor
        line(y, f"{label} ≤ {lim:g}{unit}", f"{v:.2f}{unit}", v <= lim)
    d.line((a, 709, b, 709), fill=RULE, width=2)
    count = ep["goals"][0]["hold_steps"]
    text(a, 752, "连续稳定  0.50 s", 23, INK, True)
    text(b, 752, f"{held} / {count} 步", 24, TEAL if held else DIM, True, "rm")
    for i in range(count):
        x = a + round((b - a) * i / count)
        d.rounded_rectangle((x, 790, x + 12, 810), radius=3, fill=TEAL if i < held else RULE)
    text(
        a,
        858,
        f"Motrix    /    第 {f['step']} 步     ·     {f['time_s']:.2f} s" if f else "引导移动期间不计分",
        20,
        TEAL if f else DIM,
    )
    d.rectangle((0, H, W - 1, 899), fill="#EDF4F6")
    text(35, 855, "试管入架", 29, BG, True)
    text(W - 35, 855, phase, 23, BG, True, "rm")
    return np.asarray(frame)


def render(out, preview=False):
    ep = json.loads((out / "dataset.json").read_text())["episodes"][0]
    trace = json.loads((out / "trace.json").read_text())
    approach = np.load(out / "approach.npy")
    model = model_for_video(out / "scene.xml")
    data = mj.MjData(model)
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    cam = mj.MjvCamera()
    p = ep["prompt"]["functional_checker_params"]
    cx, cy = p["center_xy_m"]
    wide = np.array([0, 0.34, 1.03, 2.64, -17, 118])
    medium = np.array([0.012, 0.505, 0.857, 0.61, -41, 86])
    detail = np.array([0.35 * cx + 0.65 * 0.123, cy, 0.868, 0.39, -25, 78])

    def view(q, angle, mark=False):
        data.qpos[:] = q
        mj.mj_forward(model, data)
        cam.lookat[:], cam.distance, cam.elevation, cam.azimuth = angle[:3], *angle[3:]
        renderer.update_scene(data, camera=cam, scene_option=opt)
        img = Image.fromarray(renderer.render().copy())
        if mark:
            c = renderer.scene.camera[0]
            pos = np.mean([cc.pos for cc in renderer.scene.camera], axis=0)
            right = np.cross(c.forward, c.up)
            pts = []
            for t in np.linspace(0, np.pi * 2, 97):
                v = np.array([cx + 0.015 * np.cos(t), cy + 0.015 * np.sin(t), p["plate_z_m"][1]]) - pos
                k = 0.5 * H / np.tan(np.deg2rad(17)) / (v @ c.forward)
                pts.append((W / 2 + k * (v @ right), H / 2 - k * (v @ c.up)))
            ImageDraw.Draw(img).line(pts, fill=ORANGE, width=4)
        return img

    def approach_frame(i):
        t = np.clip((i - 95) / 83, 0, 1)
        t = t * t * (3 - 2 * t)
        angle = medium * (1 - t) + detail * t
        angle[2] += 0.026 * np.sin(np.pi * np.clip((i - 60) / 120, 0, 1))
        img = view(approach[i], angle, i < 142)
        label = "提起平放的试管" if i < 55 else "转为管盖朝上" if i < 105 else "对准目标大孔"
        return panel(img, "引导演示   /   " + label, ep)

    def physics(f):
        label = "插入成功" if f["success"] else "连续计时" if f["held"] else "自由落下与接触"
        return panel(view(f["qpos"], detail), "Motrix 验证   /   " + label + "     ·     0.5×", ep, f)

    def seated(t):
        close = np.array([cx * 0.6 + 0.123 * 0.4, 0.54, 0.84, 0.29, -6, 105 if cx < 0.123 else 75])
        img = view(trace[-1]["qpos"], detail * (1 - t) + close * t)
        return panel(
            img, "结果回看   /   管底与底板接触" if trace[-1]["success"] else "结果回看", ep, trace[-1]
        )

    with mj.Renderer(model, height=H, width=W) as renderer:
        start = view(approach[0], wide)
        start.save(out / "lab.jpg", quality=95)
        opening = panel(start, "生物实验室   /   UR5e  +  Wuji Hand 2.2", ep)
        for i in [0, 86, 130, 180]:
            Image.fromarray(approach_frame(i)).save(out / f"approach_{i}.jpg", quality=95)
        Image.fromarray(physics(trace[-1])).save(out / "result.jpg", quality=95)
        Image.fromarray(seated(1)).save(out / "contact.jpg", quality=95)
        if preview:
            return
        with imageio.get_writer(
            out / "tube_insert_checksuccess.mp4",
            fps=50,
            codec="libx264",
            quality=8,
            macro_block_size=2,
            output_params=["-movflags", "+faststart", "-threads", "4"],
        ) as movie:

            def write(frame, n=1):
                for _ in range(n):
                    movie.append_data(frame)

            write(opening, 65)
            write(approach_frame(0), 40)
            for i in range(len(approach)):
                write(approach_frame(i))
            for f in trace:
                last = physics(f)
                write(last, 2)
            write(last, 40)
            for t in np.linspace(0, 1, 75):
                write(seated(t * t * (3 - 2 * t)))
            write(seated(1), 60)
