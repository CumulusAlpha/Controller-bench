"""Household tools. Local +Z runs from the tool tip to the handle."""

from math import pi

from scipy.spatial.transform import Rotation

from controller_bench.core.types import (
    BackgroundSpec,
    ObjectPart,
    ObjectSpec,
    PassiveHinge,
    Pose6D,
    SceneSpec,
)

STEEL = [0.57, 0.62, 0.68, 1]
RUBBER = [0.038, 0.055, 0.069, 1]
CLEAR = [0] * 4
PITCH = 0.00125
# Full width, thickness and parallel working length of the slotted tip.
BIT_MM = (11.0, 1.65, 3.5)


def part(name, shape, pos, size, mass, color=CLEAR, **kwargs):
    return ObjectPart(
        name=name,
        shape=shape,
        pose=Pose6D(pos=pos),
        size=size,
        mass_fraction=mass,
        rgba=color,
        contact_time_s=0.004,
        **kwargs,
    )


def mesh(name, color, z=0, angle=0, index="", sdf=False):
    return ObjectPart(
        name=name + index,
        shape="sdf" if sdf else "mesh",
        pose=Pose6D.from_pos_quat_xyzw(
            [0, 0, z], Rotation.from_euler("z", angle).as_quat()
        ),
        mass_fraction=1 if sdf else 0,
        rgba=color,
        contype=4 if sdf else 0,
        conaffinity=4 if sdf else 0,
        contact_time_s=0.008 if sdf else None,
        mesh_path=f"assets/tools/meshes/turning/{name}.stl",
    )


def driver_and_screw(clocking):
    frame = Rotation.from_euler("z", clocking)
    bit_half = [d / 2000 for d in BIT_MM]
    driver = ObjectSpec(
        name="driver",
        object_id="driver",
        mass=0.075,
        initial_pose=Pose6D.from_pos_quat_xyzw([0, 0.38, 0.04365], frame.as_quat()),
        friction=[0.42, 0.002, 0.0001],
        parts=[
            mesh("driver_grip", [0.89, 0.20, 0.045, 1], 0.088),
            *[mesh("inlay", RUBBER, 0.088, i * pi / 3, str(i)) for i in range(6)],
            mesh("driver_neck", STEEL, 0.079),
            mesh("blade", [0.45, 0.50, 0.56, 1]),
            part("handle", "cylinder", [0, 0, 0.132], [0.0135, 0.043], 0.65),
            part("shaft", "cylinder", [0, 0, 0.0465], [0.003, 0.0325], 0.29),
            part("shoulder", "box", [0, 0, 0.00875], [0.0044, 0.0016, 0.00525], 0.045),
            part(
                "bit",
                "box",
                [0, 0, bit_half[2]],
                bit_half,
                0.015,
                conaffinity=5,
            ),
        ],
    )
    screw = ObjectSpec(
        name="screw",
        object_id="screw",
        mass=0.012,
        initial_pose=Pose6D.from_pos_quat_xyzw([0, 0.38, 0.04125], frame.as_quat()),
        hinge=PassiveHinge(
            axis=(0, 0, -1),
            travel_rad=13 * pi,
            damping=0.00012,
            friction_nm=0.0008,
            lead_m_per_turn=PITCH,
        ),
        parts=[mesh("m8_pan", STEEL, sdf=True)],
        friction=[0.03, 0, 0],
    )
    return driver, screw


def make_scene(clocking):
    background = BackgroundSpec.workbench()
    background.mjcf_path = "assets/tools/mjcf/screw_jig.xml"
    return SceneSpec(
        robot_id="floating_wuji2",
        initial_hand_pose=Pose6D(pos=[-0.32, 0.55, 0.34]),
        objects=list(driver_and_screw(clocking)),
        background=background,
    )
