"""Shared UR5e joint targets for bimanual script policies."""

from math import acos, atan2, cos, pi, sin, sqrt


def point(side, base_xy, x, y, z, *, hand):
    """UR5e elbow-up inverse kinematics with downward hand, z relative to tabletop."""
    # Convert the extended middle fingertip to the hand mount frame.
    curled = [0.9, 0, 1.3, 1]
    if hand == "sharpa":
        pad_x, pad_y, length = 0.010, 0.0, 0.205
        # Sharpa has a fifth thumb joint and a separate little-finger CMC.
        fingers = [0.5, 0, 0.45, 0, 0.6] + curled + [0] * 4 + curled + [0] + curled
    elif hand == "wuji2":
        pad_x, pad_y, length = 0.008, (0.0115 if side < 0 else 0.012), 0.210
        fingers = [0.3, -0.45, 0.25, 0.3] + curled + [0] * 4 + curled * 2
    else:
        raise ValueError(f"Unsupported sorter hand: {hand}")
    dx = side * (x - base_xy[0]) + pad_x
    dy = y - pad_y - base_xy[1]
    dz = z + length + 0.1 - 0.163
    r = sqrt(dx * dx + dy * dy - 0.134**2)
    pan = atan2(-dx, dy) - atan2(0.134, r)
    reach = r + 0.1
    elbow = acos((reach**2 + dz**2 - 0.425**2 - 0.392**2) / (2 * 0.425 * 0.392))
    lift = -atan2(dz, reach) - atan2(0.392 * sin(elbow), 0.425 + 0.392 * cos(elbow))
    wrist = pi / 2 - lift - elbow
    if side < 0:
        # The left base faces the opposite way and its elbow bends in reverse.
        return [-pan, -pi - lift, -elbow, pi - wrist, -pi / 2, -pan] + fingers
    return [pan, lift, elbow, wrist, pi / 2, pan] + fingers
