"""Render saved Motrix states with MuJoCo. The overlay uses recorded evaluator samples."""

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

W, H = 1216, 900
WIDE = [0, 0.12, 0.76, 3.48, -19, 76]
DESK = [0, 0.075, 0.84, 1.00, -37, 90]
CLOSE = [0, 0.075, 0.759, 0.62, -56, 90]


def load_scene(out):
    root = ET.parse(out / "scene.xml").getroot()
    for a in root.findall("asset/*[@file]"):
        a.set("file", str((out / a.get("file")).resolve()))
    world = root.find("worldbody")
    for g in world.iter("geom"):
        if any(hand in g.get("mesh", "") for hand in ("wuji2:", "sharpa:")) and g.get("group") != "1":
            g.set("rgba", "0 0 0 0")
    ET.SubElement(
        world,
        "light",
        pos="-.26 1.28 2.80",
        dir=".12 -.53 -1",
        diffuse=".425 .4 .365",
        specular=".32 .31 .29",
        cutoff="66",
        exponent="1",
        castshadow="true",
    )
    ET.SubElement(
        world,
        "light",
        pos=".85 -.85 2.25",
        dir="-.6 .58 -1",
        diffuse=".26 .28 .31",
        specular=".20 .21 .23",
        castshadow="false",
        cutoff="75",
    )
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    model.vis.global_.offwidth = W
    model.vis.global_.offheight = H
    model.vis.global_.fovy = 34
    model.vis.quality.shadowsize = 4096
    model.vis.quality.offsamples = 4
    model.vis.map.znear = 0.001
    model.vis.map.zfar = 35
    model.vis.headlight.ambient[:] = 0.415
    model.vis.headlight.diffuse[:] = 0.135
    return model


@lru_cache(None)
def font(size, bold):
    directory = Path(os.getenv("CBENCH_CJK_FONT_DIR", "/usr/share/fonts/opentype/noto"))
    file = directory / ("NotoSansCJK-" + ("Bold" if bold else "Regular") + ".ttc")
    return ImageFont.truetype(str(file), size, index=2)


def panel(view, f, cells, seed):
    ink = "#172A36"
    muted = "#57717F"
    jade = "#087C6C"
    pale = "#DBE6E8"
    frame = Image.new("RGB", (1600, H), "#F6F9F9")
    frame.paste(view)
    draw = ImageDraw.Draw(frame)
    a, b = W + 30, 1570

    def write(x, y, msg, size=22, color=ink, bold=False, anchor="lm"):
        draw.text((x, y), msg, font=font(size, bold), fill=color, anchor=anchor)

    write(a, 43, "TRACK  5     /     MOTRIX", 19, jade, True)
    write(a, 99, "双臂形状配对", 37, ink, True)
    write(a, 150, "CheckSuccess", 22, muted)
    if f["success"]:
        write(b, 150, "通过", 23, jade, True, "rm")
    draw.line([a, 190, b, 190], fill=pale, width=2)
    score = f["score"]
    write(a, 253, str(int(score)) if score is not None else "—", 70, jade, True)
    write(b, 271, "/  100  分", 24, muted, True, "rm")
    metrics = f["metrics"]
    for i, (n, title, color) in enumerate(
        [
            ("star", "五角星", "#F5B723"),
            ("triangle", "三角形", "#287FEA"),
            ("cross", "十字", "#13B77B"),
            ("hexagon", "六边形", "#EB5145"),
        ]
    ):
        y = 358 + i * 94
        p = np.array(cells[n]["outline"])
        p = p * [1, -1]
        p -= 0.5 * (p.min(axis=0) + p.max(axis=0))
        p = p * 40 / np.ptp(p, axis=0).max() + [a + 21, y]
        draw.polygon([tuple(row) for row in p], fill=color)
        ready = metrics.get(n + "_ready")
        flat = metrics.get(n + "_tilt_rad", np.pi / 2 if i >= 2 else 0) < 0.1
        held = metrics.get(n + "_held_s", 0)
        status = "已入槽" if ready else "稳定中" if held else "待入槽" if flat else "待翻平"
        write(a + 57, y, title, 23, ink, True)
        write(b - 56, y, status, 18, jade if ready or held else muted, False, "rm")
        write(b, y, "25" if ready else "0", 23, jade if ready else muted, True, "rm")
        draw.rounded_rectangle((a, y + 31, b, y + 38), radius=3, fill=pale)
        if held:
            draw.rounded_rectangle(
                (a, y + 31, a + (b - a) * min(1, held / 0.30), y + 38), radius=3, fill=jade
            )
    draw.line([a, 722, b, 722], fill=pale, width=2)
    write(a, 764, "轮廓入槽并贴底，稳定 0.30 秒", 20, ink, True)
    write(a, 803, "每块 25 分，离槽扣回", 20, muted)
    write(a, 860, f"SEED  {seed:02d}", 17, muted, True)
    label = "结束后撤手" if f["retreat"] else f"{f['time_s']:.2f} s"
    write(b, 860, label, 19, jade, True, "rm")
    return np.asarray(frame)


def render(out, preview=False):
    trace = json.loads((out / "trace.json").read_text())
    model = load_scene(out)
    data = mj.MjData(model)
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    cam = mj.MjvCamera()

    def view(f, angle):
        data.qpos[:] = f["qpos"]
        mj.mj_forward(model, data)
        cam.lookat[:], cam.distance, cam.elevation, cam.azimuth = angle[:3], *angle[3:]
        renderer.update_scene(data, camera=cam, scene_option=opt)
        return Image.fromarray(renderer.render().copy())

    with mj.Renderer(model, height=H, width=W) as renderer:

        def shot(frame):
            step = frame["step"]
            if 0 < step < 96:
                return [0, 0.08, 1.05, 2.04, -28, 90]
            if 393 <= step <= 463:
                return [-0.312, 0.005, 0.836, 0.45, -35, 134]
            if 543 <= step <= 613:
                return [0.298, 0.005, 0.836, 0.45, -35, 46]
            if frame["retreat"]:
                t = min(1, (step - terminal) / 110)
                u = t * t * (3 - 2 * t)
                return np.array(DESK) * (1 - u) + np.array(CLOSE) * u
            return DESK

        terminal = next((f["step"] for f in trace if f["success"]), len(trace))
        for name, i in [("start", 0), ("left", 410), ("flip", 429), ("right", 560), ("end", -1)]:
            f = trace[min(len(trace) - 1, i)]
            view(f, shot(f)).save(out / (name + ".jpg"), quality=95)
        home = view(trace[0], WIDE)
        home.save(out / "home.jpg", quality=95)
        episode = json.loads((out / "dataset.json").read_text())["episodes"][0]
        cells = episode["prompt"]["functional_checker_params"]["cells"]
        seed = episode["metadata"]["seed"]

        def overlay(img, f):
            return panel(img, f, cells, seed)

        last = overlay(view(trace[-1], shot(trace[-1])), trace[-1])
        Image.fromarray(last).save(out / "result.jpg", quality=95)
        if preview:
            return
        with imageio.get_writer(
            out / "shape_placement_checksuccess.mp4",
            fps=25,
            codec="libx264",
            quality=8,
            macro_block_size=2,
            output_params=["-movflags", "+faststart", "-threads", "4"],
        ) as movie:

            def repeat(frame, count):
                for _ in range(count):
                    movie.append_data(frame)

            repeat(overlay(home, trace[0]), 38)
            repeat(overlay(view(trace[0], DESK), trace[0]), 28)
            for f in trace[2::2]:
                movie.append_data(overlay(view(f, shot(f)), f))
            repeat(last, 37)


if __name__ == "__main__":
    import sys

    render(Path(sys.argv[1]), "--preview" in sys.argv)
