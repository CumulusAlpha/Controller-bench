"""Shared hollow ceramic mug. Dimensions are in metres."""

from math import cos, pi, sin, tan

from controller_bench.core.types import BackgroundSpec, ObjectPart, ObjectSpec, Pose6D

HANDLE_RADIUS = 0.030
GRIP_RADIUS = 0.005
RADIUS = 0.038
HALF_HEIGHT = 0.047
WHITE = [0.94, 0.94, 0.94, 1]
BROWN = [0.39, 0.22, 0.13, 1]
BASE_THICKNESS = 0.003


def mug_background(*, mjcf_path: str | None = None) -> BackgroundSpec:
    """Leave an 82 cm aisle between the table and the kitchen counter."""
    room = BackgroundSpec.home(mjcf_path=mjcf_path)
    room.kitchen_offset_y_m = -0.75
    return room


def make_mug(x: float, y: float, *, inverted: bool) -> ObjectSpec:
    # Local +Z points from the brown base to the open rim. The handle lies on +X.
    half_base = BASE_THICKNESS / 2
    parts = [
        ObjectPart(
            name="base",
            shape="cylinder",
            size=[RADIUS, half_base],
            pose=Pose6D(pos=[0, 0, -HALF_HEIGHT + half_base]),
            mass_fraction=0.25,
            rgba=BROWN,
            contact_time_s=0.004,
        )
    ]
    # Separate wall segments leave the mouth open for fingertip contacts.
    sides = 16
    for i in range(sides):
        a = 2 * pi * i / sides
        r = RADIUS - 0.002
        parts.append(
            ObjectPart(
                name=f"wall_{i}",
                shape="box",
                size=[0.002, RADIUS * tan(pi / sides), HALF_HEIGHT - half_base],
                pose=Pose6D(
                    pos=[r * cos(a), r * sin(a), half_base],
                    quat_wxyz=[cos(a / 2), 0, 0, sin(a / 2)],
                ),
                mass_fraction=0.65 / sides,
                rgba=[0, 0, 0, 0],
                contact_time_s=0.004,
            )
        )
    # Round grip with a clear opening between the handle and the cup.
    for i in range(8):
        a = (i + 0.5) * pi / 8
        r = HANDLE_RADIUS * cos(pi / 16)
        parts.append(
            ObjectPart(
                name=f"handle_{i}",
                shape="capsule",
                size=[GRIP_RADIUS, HANDLE_RADIUS * sin(pi / 16)],
                pose=Pose6D(
                    pos=[RADIUS + r * sin(a), 0, r * cos(a)],
                    quat_wxyz=[cos(a / 2 + pi / 4), 0, sin(a / 2 + pi / 4), 0],
                ),
                mass_fraction=0.10 / 8,
                rgba=[0, 0, 0, 0],
            )
        )
    parts.append(
        ObjectPart(
            name="porcelain",
            shape="mesh",
            mesh_path="assets/tools/meshes/mug/porcelain.stl",
            mass_fraction=0,
            contype=0,
            conaffinity=0,
            rgba=WHITE,
        )
    )
    return ObjectSpec(
        object_id="mug",
        name="mug",
        category="mug",
        mass=0.15,
        parts=parts,
        initial_pose=Pose6D(
            pos=[x, y, HALF_HEIGHT + 0.0001], quat_wxyz=[0, 1, 0, 0] if inverted else [1, 0, 0, 0]
        ),
    )
