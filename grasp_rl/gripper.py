"""Geometry of the two-jaw angular gripper the model was trained for.

Tool frame: x = approach, y = opening direction, z = across. A grasp orientation is (yaw, lean x, lean y): the gripper points straight
down, is turned to `yaw` and then leaned so that it approaches towards (lean x, lean y); the length of the lean is its angle [rad].
TCP = lowest point the finger tips reach while closing, on the gripper axis.
"""
import numpy as np

PIVOT_Y = .0205                                 # m, jaw shaft from the gripper axis
TIP_Y, TIP_D = .06380595759372229, .09250342880198731           # m, finger tip from the shaft when open: outwards, forwards
PAD_Y = .086                                    # m, open finger tip from the axis
TIP_R = float(np.hypot(TIP_Y, TIP_D))
TIP_A = float(np.arctan2(TIP_Y, TIP_D))
Z_MIN = .006                                    # m, lowest TCP above the support surface


def tip_gap(angle):
    """Distance between the finger tips at a jaw angle (0 = open)."""
    return 2 * (PIVOT_Y + TIP_R * np.sin(TIP_A - angle))


def tip_rise(angle):
    """Height of the finger tips above the TCP."""
    return TIP_R * (1 - np.cos(TIP_A - angle))


def jaw_angle(width):
    """Jaw angle at which the tips are `width` apart."""
    return TIP_A - np.arcsin(np.clip((np.asarray(width) / 2 - PIVOT_Y) / TIP_R, -1, np.sin(TIP_A)))


OPENING = float(tip_gap(0.))


def tool_axes(rot):
    """(N, 3) orientations -> (N, 3, 3), columns approach, opening, across."""
    rot = np.asarray(rot, float).reshape(-1, 3)
    yaw, lean = rot[:, 0], rot[:, 1:]
    c, s, o = np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)
    R = np.stack([np.stack([o, c, s], -1), np.stack([o, s, -c], -1), np.stack([o - 1, o, o], -1)], -2)
    t = np.hypot(lean[:, 0], lean[:, 1])
    x, y = lean[:, 0] / np.maximum(t, 1e-12), lean[:, 1] / np.maximum(t, 1e-12)
    a, b = np.sin(t), 1 - np.cos(t)
    L = np.stack([np.stack([1 - b * x * x, -b * x * y, -a * x], -1), np.stack([-b * x * y, 1 - b * y * y, -a * y], -1),
                  np.stack([a * x, a * y, 1 - b], -1)], -2)
    return L @ R


def body_points():
    """Open gripper as points in the tool frame, origin TCP; 0 = finger, 1 = housing."""
    r = float(tip_rise(0.))
    tips = [(-r, s * (PAD_Y + a), b) for s in (-1, 1) for a in (-.006, .006) for b in (-.010, .010)]
    arms = [(-r - .045, s * .058, b) for s in (-1, 1) for b in (-.010, .010)]
    palm = [(-.080, a, b) for a in (-.060, -.030, 0., .030, .060) for b in (-.035, 0., .035)]
    return np.array(tips + arms + palm), np.array([0] * 12 + [1] * 15)
