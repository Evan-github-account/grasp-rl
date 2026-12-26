"""Draws grasps into the camera image: two fingers, the bar between them and the approach line; light = low, dark = high score."""
import cv2
import numpy as np

RAMP = np.array([[0xcc, 0xe3, 0xfd], [0x51, 0x9c, 0xed], [0x0e, 0x3d, 0x7e]], float)


def colour(score):
    return tuple(int(np.interp(score, (0, .5, 1), RAMP[:, k])) for k in range(3))


def project(p, K, T):
    """Points in the support frame -> pixels."""
    T = np.asarray(T, float).reshape(3, 4)
    c = (np.asarray(p, float) - T[:, 3]) @ T[:, :3]
    return np.stack([K[0, 0] * c[:, 0] / c[:, 2] + K[0, 2], K[1, 1] * c[:, 1] / c[:, 2] + K[1, 2]], -1)


def draw_grasps(rgb, g, K, T, best_only=True, scale=2):
    """rgb (h, w, 3) uint8, g: result of GraspPredictor.predict; best_only: one grasp per object."""
    out = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    seen, todo = set(), []
    for i in range(len(g["score"])):
        if not best_only or g["id"][i] not in seen:
            seen.add(g["id"][i]), todo.append(i)
    for i in todo[::-1]:
        p, a, o, w = g["pos"][i], g["approach"][i], g["opening"][i], g["width"][i] / 2 + .008
        l, r, b = p - w * o, p + w * o, -.045 * a
        q = np.round(project(np.array([l, l + b, r, r + b, p + b, p + 2 * b]), K, T) * scale).astype(int)
        for c, t in (((255, 255, 255), 9), (colour(g["score"][i]), 5)):
            for m, n in ((0, 1), (2, 3), (1, 3), (4, 5)):
                cv2.line(out, tuple(map(int, q[m])), tuple(map(int, q[n])), c, t, cv2.LINE_AA)
    return out
