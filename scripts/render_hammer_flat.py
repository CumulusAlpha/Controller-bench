"""Render recorded Motrix states. MuJoCo is only used for forward kinematics and rasterization."""

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from render_hammer_nail import load, mj

DETAIL = ([0.028, 0.65, 0.109], 0.584, -21, -106)
OVERVIEW = ([0, 0.368, 0.26], 1.62, -24, -136)
TOP = ([0.022, 0.648, 0.058], 0.53, -78, -90)
SIZE = (960, 600)


class Replay:
    def __init__(self, path):
        self.model = load(path / "scene.xml")
        self.model.geom("bench_table").rgba[:3] = [0.206, 0.232, 0.246]
        self.data = mj.MjData(self.model)
        self.poses = np.load(path / "qpos.npy")
        self.trace = json.loads((path / "trace.json").read_text())
        if len(self.trace) != len(self.poses) or self.poses.shape[1] != self.model.nq:
            raise ValueError("Pose, model and trace dimensions disagree")
        self.options = mj.MjvOption()
        self.options.geomgroup[3] = 0
        self.renderer = mj.Renderer(self.model, width=SIZE[0], height=SIZE[1])

    def image(self, index, view):
        self.data.qpos[:] = self.poses[index]
        mj.mj_forward(self.model, self.data)
        cam = mj.MjvCamera()
        cam.lookat[:], cam.distance, cam.elevation, cam.azimuth = view
        self.renderer.update_scene(self.data, camera=cam, scene_option=self.options)
        return Image.fromarray(self.renderer.render().copy())


def render_rollout(out, replay):
    """Show the real control samples and the evaluator's own trace together."""
    episode = json.loads((out / "dataset.json").read_text())["episodes"][0]
    target = episode["goals"][-1]["hold_steps"]
    result = json.loads((out / "result.json").read_text())
    font = ImageFont.truetype("DejaVuSans.ttf", 20)
    dt = replay.trace[1]["sim_time_s"] - replay.trace[0]["sim_time_s"]
    with imageio.get_writer(
        out / "rollout.mp4", fps=1 / dt, codec="libx264", quality=8, macro_block_size=2
    ) as writer:
        for i, row in enumerate(replay.trace):
            panel = Image.new("RGB", (960, 680), "#16212b")
            panel.paste(replay.image(i, DETAIL))
            draw = ImageDraw.Draw(panel)
            stages = " / ".join(row["passed"]) or "none"
            gap = (
                f"{row['clearance_m'] * 1000:.1f} mm" if "clearance_m" in row else "n/a"
            )
            status = "success" if row["success"] else "running"
            if i == len(replay.trace) - 1 and result["failure_reason"]:
                status = result["failure_reason"]
            draw.text(
                (16, 610),
                f"{row['sim_time_s']:.2f} s    Depth {row['depth_m'] * 1000:.2f} mm    "
                f"Face gap {gap}    Hold {row['held_steps']}/{target}",
                font=font,
                fill="#e0ecf6",
            )
            draw.text(
                (16, 645), f"{status}    Stages: {stages}", font=font, fill="#ffb858"
            )
            writer.append_data(np.asarray(panel))


def render_scene(out):
    replay = Replay(out)
    try:
        render_rollout(out, replay)
        index = min(25, len(replay.poses) - 1)
        for label, view in (("scene", DETAIL), ("overview", OVERVIEW), ("top", TOP)):
            replay.image(index, view).save(out / f"{label}.png")
        views = out / "views"
        views.mkdir(exist_ok=True)
        for angle in range(-180, 1, 10):
            replay.image(index, (DETAIL[0], 0.618, -25, angle)).resize((720, 450)).save(
                views / f"{angle}.jpg", quality=86
            )
        with imageio.get_writer(
            out / "inspection.mp4",
            fps=30,
            codec="libx264",
            quality=8,
            macro_block_size=2,
        ) as writer:
            for angle in np.linspace(-152, -44, 121):
                writer.append_data(
                    np.asarray(replay.image(index, (DETAIL[0], 0.618, -25, angle)))
                )
    finally:
        replay.renderer.close()


def render_probes(out):
    directory = out / "diagnostics"
    nail = json.loads((out / "dataset.json").read_text())["episodes"][0]["scene"][
        "objects"
    ][1]["initial_pose"]["pos"]
    view = ([nail[0] + 0.037, nail[1], 0.135], 0.51, -14, -99)
    font = ImageFont.truetype("DejaVuSans.ttf", 20)
    hit = Replay(directory / "hit")
    miss = Replay(directory / "miss")
    try:
        with imageio.get_writer(
            directory / "impact_comparison.mp4",
            fps=10,
            codec="libx264",
            quality=8,
            macro_block_size=2,
        ) as writer:
            for i in range(max(len(hit.poses), len(miss.poses))):
                panel = Image.new("RGB", (1280, 472), "#16212b")
                draw = ImageDraw.Draw(panel)
                for x, name, record in [
                    (0, "On axis", hit),
                    (640, "50 mm offset", miss),
                ]:
                    j = min(i, len(record.poses) - 1)
                    img = record.image(j, view).resize(
                        (640, 400), Image.Resampling.LANCZOS
                    )
                    panel.paste(img, (x, 0))
                    sample = record.trace[j]
                    label = (
                        "Strike detected"
                        if "strike" in sample["passed"]
                        else "No strike"
                    )
                    draw.text(
                        (x + 15, 410),
                        f"{name}    /    {sample['sim_time_s']:.2f} s    /    {label}",
                        font=font,
                        fill="#e0ecf6",
                    )
                    draw.text(
                        (x + 15, 440),
                        f"Nail travel  {1000 * sample['depth_m']:.2f} mm",
                        font=font,
                        fill="#ffb858",
                    )
                writer.append_data(np.asarray(panel))
                panel.resize((832, 307), Image.Resampling.LANCZOS).save(
                    directory / f"frame_{i:02}.jpg", quality=85
                )
    finally:
        hit.renderer.close()
        miss.renderer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--probes", action="store_true")
    args = parser.parse_args()
    render_scene(args.out)
    if args.probes:
        render_probes(args.out)
