"""Rules every grasp has to pass before it is put out:

1. only the topmost items of a pile: an item that lies under another one gets no grasp (covered);
2. open gripper: fingers and housing stay clear of everything (open_room);
3. closing: the fingers must not sweep into any other item (closing_hits).
"""
import cv2
import numpy as np

from . import gripper as rb
from .gripper import body_points

STEP = .010         # m, height step at a common edge from which the higher item counts as lying on top
SHARE = .12         # share of the visible outline of an item that has to be overlapped
MARGIN = .004       # m between the open gripper and everything
SWEEP = -.004       # m, the surfaces of other items have to stay this far below the path of the closing finger tips
RAISED = .008      # m above the support plane: something lies there
ALLOW = 0           # cells that may violate this
SHADOW = 12         # cells; so far into an area without depth the height beside it is assumed to go on
UNKNOWN = -2        # raised, but not reported by the detector
_DJ, _DI = np.array([-1, -1, -1, 0, 0, 1, 1, 1]), np.array([-1, 0, 1, -1, 1, -1, 0, 1])


def item_map(H, L):
    """Labels without the gaps from missing depth; UNKNOWN for raised cells of no reported item."""
    L = L.astype(np.int16)
    L = np.where((L < 0) & (H > .012), cv2.dilate(L, np.ones((5, 5))), L)
    return np.where((L < 0) & (H > .020), UNKNOWN, L)


def solid(H, L, hole):
    """Height map and labels for the collision checks: what the camera could not see is taken to be as high as the
    highest thing beside it, and to belong to it. Beyond the edge of the picture everything is blocked. L: item_map."""
    H, L, hole = H.copy(), L.copy(), hole.copy()
    ny, nx = H.shape
    n, part = cv2.connectedComponents(np.uint8(hole), connectivity=4)      # beyond the picture: nobody knows what is there
    beyond = np.isin(part, np.setdiff1d(np.r_[part[:, 0], part[:, -1]], 0))
    H[beyond], L[beyond], hole[beyond] = .3, UNKNOWN, False
    for _ in range(SHADOW):
        j, i = np.nonzero(hole)
        if not len(j):
            break
        seen = np.where(hole, -1, H)
        b, a = np.clip(j[:, None] + _DJ, 0, ny - 1), np.clip(i[:, None] + _DI, 0, nx - 1)
        n = seen[b, a]
        k = n.argmax(1)
        r = np.arange(len(j))
        ok = n[r, k] >= 0
        j, i, k, r = j[ok], i[ok], k[ok], r[ok]
        up = n[r, k] >= H[j, i]
        H[j, i] = np.maximum(H[j, i], n[r, k])
        L[j[up], i[up]] = L[b[r, k], a[r, k]][up]
        hole[j, i] = False
    return H, L


def covered(H, L, step=None, share=None):
    """Ids of the items that another item lies on. H height map, L item_map."""
    step, share = STEP if step is None else step, SHARE if share is None else share
    n = max(int(L.max()) + 1, 1)
    under, edge = np.zeros(n), np.zeros(n)
    for a, b in ((np.s_[:, :-2], np.s_[:, 2:]), (np.s_[:-2], np.s_[2:])):
        for p, q in ((a, b), (b, a)):                               # p: the item in question, q: what is beside it
            m = (L[p] >= 0) & (L[p] != L[q])
            i = L[p][m]
            edge += np.bincount(i, minlength=n)
            under += np.bincount(i, (L[q][m] != -1) & (H[q][m] - H[p][m] > step), n)
    return np.flatnonzero(under > np.maximum(share * edge, 6))


def _cells(P, x0, y0, cell):
    return np.floor((P[..., 0] - x0) / cell).astype(int), np.floor((P[..., 1] - y0) / cell).astype(int)


def open_room(H, x0, y0, cell, pos, rot):
    """Smallest height of the open gripper above whatever is below it, per grasp."""
    P, kind = body_points()
    P = pos[:, None] + np.einsum("nij,kj->nki", rb.tool_axes(rot), P)
    u, v = _cells(P, x0, y0, cell)
    maps = np.stack(height_maps(H, cell))
    ok = (u >= 0) & (u < H.shape[1]) & (v >= 0) & (v < H.shape[0])
    there = np.where(ok, maps[kind[None], v.clip(0, H.shape[0] - 1), u.clip(0, H.shape[1] - 1)], np.where(kind == 0, .3, 0.)[None])
    return (P[..., 2] - there).min(1)


def closing_hits(H, L, x0, y0, cell, pos, rot, width, own):
    """True where a finger would run into an item other than `own` between open and closed."""
    y = np.arange(0, rb.OPENING / 2 + .012, .004)
    out = np.zeros(len(pos), int)
    if not len(pos):
        return out > 0
    R = rb.tool_axes(rot)
    # lowest point of the finger (12 mm thick) at distance y from the axis while it closes down to `width`
    rise = rb.tip_rise(rb.jaw_angle(np.clip(2 * (y[None] - .012), np.asarray(width)[:, None], rb.OPENING)))
    for s in (-1, 1):
        for across in (-.015, -.005, .005, .015):
            t = np.stack([-rise, np.broadcast_to(s * y, rise.shape), np.full_like(rise, across)], -1)
            P = pos[:, None] + np.einsum("nij,nkj->nki", R, t)
            u, v = _cells(P, x0, y0, cell)
            ok = (u >= 0) & (u < H.shape[1]) & (v >= 0) & (v < H.shape[0])
            v, u = v.clip(0, H.shape[0] - 1), u.clip(0, H.shape[1] - 1)
            out += (ok & (L[v, u] != np.asarray(own)[:, None]) & (H[v, u] > RAISED) & (H[v, u] > P[..., 2] + SWEEP)).sum(1)
    return out > ALLOW


def height_maps(H, cell):
    """Height maps grown by the radius of the body points: fingers (8 mm), housing (18 mm)."""
    return [cv2.dilate(H, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * n + 1,) * 2)) for n in (int(round(.008 / cell)), int(round(.018 / cell)))]
