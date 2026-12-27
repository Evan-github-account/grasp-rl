"""Depth image in, grasps out."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import checks, fast
from . import gripper as gr
from .model import PolicyNetworks

WEIGHTS = Path(__file__).resolve().parents[1] / "weights/grasp_rl.pt"
STACKING = WEIGHTS.parent / "stacking.pt"
REMOVAL = ("model", "geometry", None)
REASONS = ("", "outside the area", "below another object", "contact with something else", "too shallow", "width", "contact while closing", "low score")
CELL = .004                                     # m, height map resolution the networks were trained with


@dataclass
class Limits:
    max_lean: float = 30.                       # deg from straight down, the model knows nothing beyond 30
    min_width: float = .020                     # m, thinner spots slip out of the jaws
    max_width: float = .125                     # m
    min_engage: float = .014                    # m the finger tips reach below the top of the object
    min_score: float = .02
    samples: int = 48                           # grasps generated per object; the best ones are chosen from them
    explain: bool = False                       # predict: generate grasps for objects below others too, only to report them in "rejected"
    per_object: int = 3                         # grasps returned per object, at most
    top_only: bool = True                       # piles: only objects with nothing on top of them, no contact with neighbours
    along: float = 0.                           # m, position error (1 sigma) in x for an additional refinement, e.g. .012; 0 = off, as tested
    across: float = .006                        # m, the same in y
    turn: float = 8.                            # deg
    rounds: int = 2                             # refinement steps


class GraspPredictor:
    """Frame of all results: x, y in the support plane, z up from it, metres."""

    def __init__(self, weights=WEIGHTS, device=None, limits=None, removal="model"):
        """removal: what happens to grasps in a pile that cannot be executed.
        "model":    objects below others are found by a small network, contact of the gripper by its shape
        "geometry": objects below others are found by comparing heights, contact as above
        None:       nothing is removed for stacking or contact; only area, lean, width, depth and score are checked"""
        import torch
        self.net = PolicyNetworks(str(weights), torch.cuda.is_available() if device is None else str(device).startswith("cuda"))
        self.gpu = self.net.dev != "cpu"                            # geometry on the graphics card as well, as far as possible
        self.lim = limits or Limits()
        self.removal, self.stacking = self._method(removal), None

    @staticmethod
    def _method(removal):
        if removal not in REMOVAL:
            raise ValueError(f"removal must be one of {REMOVAL}, not {removal!r}")
        return removal

    def _below(self, H, full, hole, removal):
        """Ids of the objects that another one lies on."""
        if removal == "geometry":
            return checks.covered(H, full)
        if self.stacking is None:
            from .stacking import Stacking
            self.stacking = Stacking(STACKING, self.net.dev)
        return self.stacking(H, full, hole, CELL)

    # ---------------------------------------------------------------- input
    def height_map(self, depth, labels, K, T, area):
        """Highest point per cell, cells without depth, object id per cell, origin."""
        x0, y0 = area[0] - .16, area[2] - .02                       # the surroundings matter for the checks
        nx, ny = int((area[1] - area[0] + .32) / CELL), int((area[3] - area[2] + .04) / CELL)
        if self.gpu:
            return (*fast.height_map(depth, labels, K, T, x0, y0, nx, ny, CELL, self.net.dev), x0, y0)
        v, u = np.nonzero(depth > 0)
        z = depth[v, u].astype(float)
        p = np.stack([(u + .5 - K[0, 2]) * z / K[0, 0], (v + .5 - K[1, 2]) * z / K[1, 1], z], -1) @ T[:, :3].T + T[:, 3]
        i, j = np.floor((p[:, 0] - x0) / CELL).astype(int), np.floor((p[:, 1] - y0) / CELL).astype(int)
        k = np.flatnonzero((i >= 0) & (i < nx) & (j >= 0) & (j < ny))[::-1]
        k = k[np.argsort(p[k, 2].astype(np.float32), kind="stable")]                   # the highest one is written last
        H, L = np.full((ny, nx), np.nan, np.float32), np.full((ny, nx), -1, np.int16)
        H[j[k], i[k]], L[j[k], i[k]] = p[k, 2], labels[v[k], u[k]]
        hole = np.isnan(H)
        near = cv2.dilate(np.where(hole, -1, H).astype(np.float32), np.ones((5, 5)))
        H = np.where(hole, np.where(near > -1, near, 0.), H).astype(np.float32)
        return cv2.medianBlur(np.maximum(H, 0), 3), hole, L, x0, y0

    @staticmethod
    def _raised(depth, labels, K, T, area, low, step):
        """Pixels that stand on the plane without a label, and those of them that are not at a height step."""
        v, u = np.indices(depth.shape) + .5
        ray = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(depth.shape)], -1) @ T[:, :3].T
        z = cv2.medianBlur(np.where(depth > 0, ray[..., 2] * depth + T[2, 3], 0).astype(np.float32), 5)
        s = (z - T[2, 3]) / ray[..., 2]
        x, y = ray[..., 0] * s + T[0, 3], ray[..., 1] * s + T[1, 3]
        up = (z > low) & (cv2.dilate(np.uint8(labels >= 0), np.ones((9, 9))) == 0) & (x > area[0] - .16) & (x < area[1] + .16) & (y > area[2] + .012) & (y < area[3] - .012)
        up = cv2.morphologyEx(np.uint8(up), cv2.MORPH_OPEN, np.ones((5, 5)))
        core = np.uint8((up > 0) & (cv2.morphologyEx(z, cv2.MORPH_GRADIENT, np.ones((3, 3))) < step))
        return up, core

    def segment(self, depth, labels, K, T, area, low=.014, step=.012, least=350):
        """Adds everything that stands on the plane but has no label yet, separated at height steps. Returns labels, new ids."""
        labels = labels.copy()
        up, core = fast.raised(depth, labels, K, T, area, low, step, self.net.dev) if self.gpu else self._raised(depth, labels, K, T, area, low, step)
        n, part, stat, _ = cv2.connectedComponentsWithStats(core, connectivity=4)
        lab = np.zeros(depth.shape, np.int32)
        for i, k in enumerate([k for k in range(1, n) if stat[k, cv2.CC_STAT_AREA] >= least / 3]):
            lab[part == k] = i + 1
        for _ in range(6):                                          # give the steep edges back to the part they belong to
            lab = np.where((lab == 0) & (up > 0), cv2.dilate(lab.astype(np.float32), np.ones((3, 3))).astype(np.int32), lab)
        new, first = [], int(labels.max()) + 1
        for i in range(1, lab.max() + 1):
            if (lab == i).sum() >= least:
                labels[lab == i] = first + len(new)
                new.append(first + len(new))
        return labels, new

    # ------------------------------- the two steps on their own: model, collision filter
    def propose(self, depth, K, T, area, labels=None, unknown=True):
        """Model only: all generated grasps of every object with their scores, best first, without any check of piles or collisions.
        Input as in predict. Hand the result to remove_collisions, or to a filter of your own."""
        depth, K, T = np.asarray(depth, np.float32), np.asarray(K, float).reshape(3, 3), np.asarray(T, float).reshape(3, 4)
        labels = np.full(depth.shape, -1, np.int16) if labels is None else np.asarray(labels, np.int16)
        if unknown:
            labels = self.segment(depth, labels, K, T, area)[0]
        H, hole, L, x0, y0 = self.height_map(depth, labels, K, T, area)
        pose, p, own = self.net(H, L, x0, y0, CELL, list(np.unique(L[L >= 0])), self.lim.samples)
        k = np.argsort(-p, kind="stable")
        return dict(self._result(pose[k], p[k], own[k]), labels=labels, scene=(H, hole, L, x0, y0, area))

    def remove_collisions(self, g, removal="model"):
        """Drops the grasps of `propose` that belong to an object below another one, touch something or exceed the limits of the gripper,
        and keeps the best ones per object. removal as in GraspPredictor. Result as in predict, without the refinement."""
        m, pose = self._scene(*g["scene"], self._method(removal)), np.c_[g["pos"], g["rot"], g["width"]]
        under = np.setdiff1d(np.unique(m["L"][m["L"] >= 0]), np.unique(m["top"][m["top"] >= 0]))
        k = ~np.isin(g["id"], under)
        out = self._select(m, pose[k], g["score"][k], g["id"][k], self.lim.per_object, 200)
        return dict(self._result(*out), labels=g["labels"], rejected=self._rejected(m, pose, g["score"], g["id"], under, np.unique(out[2])))

    # ----------------------------------------------------------- prediction
    def predict(self, depth, K, T, area, labels=None, unknown=True):
        """depth [m] (0 = none); K (3, 3); T (3, 4) camera optical frame -> support plane, z up; area (x min, x max, y min, y max) in
        which grasps are wanted; labels: object id per pixel, -1 = none; unknown: also segment what has no label.

        Returns dict of arrays, best first: id, pos (TCP), rot (yaw, lean x, lean y), width, score, approach, opening (unit vectors);
        "labels", the object ids per pixel that were used; and "rejected": the best grasp of every object that has no allowed one, with
        the "reason" (one of REASONS). They show why an object is left out and must not be executed. Objects below another one are only
        listed there with Limits.explain."""
        depth, K, T = np.asarray(depth, np.float32), np.asarray(K, float).reshape(3, 3), np.asarray(T, float).reshape(3, 4)
        labels = np.full(depth.shape, -1, np.int16) if labels is None else np.asarray(labels, np.int16)
        if unknown:
            labels = self.segment(depth, labels, K, T, area)[0]
        H, hole, L, x0, y0 = self.height_map(depth, labels, K, T, area)
        m = self._scene(H, hole, L, x0, y0, area, self.removal)
        ids = np.unique(m["top"][m["top"] >= 0])
        pose, p, own = self.net(H, L, x0, y0, CELL, list(ids), self.lim.samples)
        under = np.setdiff1d(np.unique(L[L >= 0]), ids)              # generated as well, only to report them
        raw = pose, p, own
        if self.lim.explain:
            raw = [np.concatenate(v) for v in zip(raw, self.net(H, L, x0, y0, CELL, list(under), self.lim.samples))]
        out = self._select(m, pose, p, own, 8 if self.lim.along > 0 else self.lim.per_object, 120)
        if self.lim.along > 0 and len(out[1]):
            out = self._refine(m, *out)
        pose, p, own = out
        return dict(self._result(pose, p, own), labels=labels, rejected=self._rejected(m, *raw, under, np.unique(own)))

    @staticmethod
    def _result(pose, p, own):
        R = gr.tool_axes(pose[:, 3:6])
        return dict(id=own, pos=pose[:, :3], rot=pose[:, 3:6], width=pose[:, 6], score=p, approach=R[:, :, 0], opening=R[:, :, 1])

    def _rejected(self, m, pose, p, own, under, done):
        """Best grasp of every object without an allowed one, and the check it failed."""
        k = ~np.isin(own, done)
        pose, p, own = pose[k], p[k], own[k]
        pose, code = self._check(m, pose, p, own)
        code[(code != 1) & np.isin(own, under)] = 2
        best = [n[np.lexsort((-p[n], code[n] == 1))[0]] for o in np.unique(own) for n in [np.flatnonzero(own == o)]]       # inside the area if possible
        best = np.array(best, int)[np.argsort(-p[best])] if best else np.zeros(0, int)
        return dict(self._result(pose[best], p[best], own[best]), reason=np.array(REASONS)[code[best]])

    def _scene(self, H, hole, L, x0, y0, area, removal):
        full, C, own, top = L, H, None, cv2.morphologyEx(L, cv2.MORPH_CLOSE, np.ones((3, 3)))[::2, ::2]
        if self.lim.top_only and removal:
            full = checks.item_map(H, L)
            C, own = checks.solid(H, full, hole)
            top = np.where(np.isin(top, self._below(H, full, hole, removal)), -1, top)
        T = cv2.dilate(H, np.ones((5, 5)))[::2, ::2]
        return dict(H=H, L=L, C=C, own=own, top=top, T=T, x0=x0, y0=y0, area=area, contact=removal is not None)

    @staticmethod
    def _missing(C, z, rot, i, j):
        """Height by which each grasp is too low for the open gripper to stay clear of everything."""
        P, kind = gr.body_points()
        P = np.einsum("nij,kj->nki", gr.tool_axes(rot), P)
        u, v = np.round(P[..., 0] / CELL).astype(int) + i[:, None], np.round(P[..., 1] / CELL).astype(int) + j[:, None]
        inside = (u >= 0) & (u < C.shape[1]) & (v >= 0) & (v < C.shape[0])
        maps = np.stack(checks.height_maps(C, CELL))
        there = np.where(inside, maps[kind[None], v.clip(0, C.shape[0] - 1), u.clip(0, C.shape[1] - 1)], np.where(kind == 0, .3, 0.)[None])
        return np.maximum(.003 - (z[:, None] + P[..., 2] - there).min(1), 0)

    def _check(self, m, pose, p, own):
        """Poses, lifted a little where they would touch the ground, and for each the check it fails (index of REASONS, 0 = allowed)."""
        c, H, x0, y0, a = self.lim, m["H"], m["x0"], m["y0"], m["area"]
        pose, lean, code = pose.copy(), np.hypot(pose[:, 4], pose[:, 5]), np.zeros(len(pose), int)
        i, j = np.floor((pose[:, 0] - x0) / CELL + 1e-6).astype(int), np.floor((pose[:, 1] - y0) / CELL + 1e-6).astype(int)
        code[p <= c.min_score] = 7
        code[(pose[:, 0] < a[0]) | (pose[:, 0] > a[1]) | (pose[:, 1] <= a[2]) | (pose[:, 1] >= a[3]) | (i < 0) | (j < 0) | (i >= H.shape[1]) | (j >= H.shape[0])] = 1
        k = np.flatnonzero((code == 0) & (lean <= np.radians(c.max_lean) + 1e-6))
        code[(code == 0) & (lean > np.radians(c.max_lean) + 1e-6)] = 7
        if not len(k):
            return pose, code
        i, j, own, lean = i[k], j[k], own[k], lean[k]
        z, rot, width = np.maximum(pose[k, 2], gr.Z_MIN + .017 * np.sin(lean)), pose[k, 3:6], pose[k, 6]
        if not m["contact"]:
            up = 0.
        elif self.gpu:
            touch = fast.Contact(m["C"], m["own"], x0, y0, CELL, self.net.dev)
            up = touch.missing(z, rot, i, j)
        else:
            up = self._missing(m["C"], z, rot, i, j)
        z = z + up                                                  # a little too low: grasp higher
        bad = np.where(up >= .012, 3, np.where(m["T"][j // 2, i // 2] - z <= c.min_engage, 4, np.where((width >= c.max_width) | (width < c.min_width), 5, 0)))
        pose[k, 2] = z
        if m["own"] is not None:
            n = np.flatnonzero(bad == 0)
            g = pose[k[n], :3], rot[n], width[n], own[n]
            bad[n[touch.closing_hits(*g) if self.gpu else checks.closing_hits(m["C"], m["own"], x0, y0, CELL, *g)]] = 6
        code[k] = bad
        return pose, code

    def _select(self, m, pose, p, own, per_object, most):
        """Drops grasps outside the limits or with contact, keeps the best ones."""
        c, none = self.lim, (np.zeros((0, 7)), np.zeros(0), np.zeros(0, int))
        if not len(p):
            return none
        pose, code = self._check(m, pose, p, own)
        ok = code == 0
        p = p * ok
        keep, count, near = [], {}, np.zeros(len(p), int)
        for n in np.argsort(-p, kind="stable"):                     # equal scores: always the same order
            if p[n] <= c.min_score or len(keep) >= most:
                break
            if near[n] >= 2 or count.get(own[n], 0) >= per_object:
                continue
            keep.append(n)
            count[own[n]] = count.get(own[n], 0) + 1
            near += ((pose[:, :2] - pose[n, :2]) ** 2).sum(1) < .025 ** 2               # at most two within 25 mm
        return (pose[keep], p[keep], own[keep]) if keep else none

    def _refine(self, m, pose, p, own, best=4):
        """Moves the best grasps towards the middle of the region the judge likes, scored by how they do with position errors."""
        c = self.lim
        E, M = np.zeros((9, 7)), np.zeros((13, 7))
        E[1:5, 0], E[5:7, 1], E[7:9, 3] = c.along * np.array([-1.5, -.75, .75, 1.5]), (-1.4 * c.across, 1.4 * c.across), np.radians([-c.turn, c.turn])
        w = np.exp(-.5 * (E[:, 0] / c.along) ** 2)
        M[1:5, 0], M[5:9, 1], M[9:11, 3], M[11:13, 2] = (-.012, -.006, .006, .012), (-.012, -.006, .006, .012), (-.2, .2), (-.008, .008)
        if self.net.tolerant:                                       # this judge has learned the errors itself
            E, w = E[:1], w[:1]

        def judged(pose, D, own):
            P = pose[None] + D[:, None]
            P[:, :, 2] = np.maximum(P[:, :, 2], gr.Z_MIN)
            return P, self.net.judge(m["H"], m["L"], m["x0"], m["y0"], CELL, P.reshape(-1, 7), np.tile(own, len(D))).reshape(len(D), -1)

        def score(pose, own):
            return w @ judged(pose, E, own)[1] / w.sum()
        p = score(pose, own)
        go = np.concatenate([k[np.argsort(-p[k])[:best]] for o in np.unique(own) for k in [np.flatnonzero(own == o)]])
        now, poses, ps, ids = pose[go], [pose], [p], [own]
        for _ in range(c.rounds):
            P, q = judged(now, M, own[go])
            q = q ** 3 + 1e-9
            now = now + 2 * ((q / q.sum(0))[:, :, None] * (P - now[None])).sum(0)
            poses.append(now), ps.append(score(now, own[go])), ids.append(own[go])
        return self._select(m, np.vstack(poses), np.concatenate(ps), np.concatenate(ids), c.per_object, 200)
