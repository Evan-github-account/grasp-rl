"""Depth image in, grasps out."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pick_filter import REASONS, AngularGripper, PickFilter
from pick_filter.scene import CELL
from pick_filter.tools import GROUND, leaned

from .model import PolicyNetworks

WEIGHTS = Path(__file__).resolve().parents[1] / "weights/grasp_rl.pt"


@dataclass
class Limits:
    max_lean: float = 45.                       # deg from straight down, the model knows nothing beyond 45
    min_width: float = .020                     # m, thinner spots slip out of the jaws
    max_width: float = .125                     # m
    min_engage: float = .014                    # m the finger tips reach below the top of the object
    min_score: float = .02
    samples: int = 48                           # grasps generated per object; the best ones are chosen from them
    explain: bool = False                       # predict: generate grasps for objects below others too, only to report them in "rejected"
    per_object: int = 3                         # grasps returned per object, at most
    along: float = 0.                           # m, position error (1 sigma) in x for an additional refinement, e.g. .012; 0 = off, as tested
    across: float = .006                        # m, the same in y
    turn: float = 8.                            # deg
    rounds: int = 2                             # refinement steps


class GraspPredictor:
    """Frame of all results: x, y in the support plane, z up from it, metres."""

    def __init__(self, weights=WEIGHTS, device=None, limits=None, removal="model", tool=None):
        """removal: what happens to grasps in a pile that cannot be executed.
        "model":    objects below others are found by a small network, contact of the gripper by its shape
        "geometry": objects below others are found by comparing heights, contact as above
        None:       nothing is removed for stacking or contact; only area, lean, width, depth and score are checked
        "model" falls back to "geometry" with a warning if its network cannot be loaded.
        tool: the gripper, default pick_filter.AngularGripper with the values of `limits`"""
        import torch
        self.net = PolicyNetworks(str(weights), torch.cuda.is_available() if device is None else str(device).startswith("cuda"))
        self.lim = c = limits or Limits()
        if tool is None:
            tool = AngularGripper(min_width=c.min_width, max_width=c.max_width, max_lean=min(c.max_lean, self.net.max_lean), min_engage=c.min_engage)
        self.filter = PickFilter(tool, removal, self.net.dev)

    # ------------------------------- the two steps on their own: model, collision filter
    def propose(self, depth, K, T, area, labels=None, unknown=True):
        """Model only: all generated grasps of every object with their scores, best first, without any check of piles or collisions.
        Input as in predict. Hand the result to remove_collisions, or to a filter of your own."""
        s = self.filter.scene(depth, K, T, area, labels, unknown, removal=None)
        pose, p, own = self.net(s.H, s.L, s.x0, s.y0, CELL, list(np.unique(s.L[s.L >= 0])), self.lim.samples, s.hole)
        k = np.argsort(-p, kind="stable")
        return dict(self._result(pose[k], p[k], own[k]), labels=s.labels, scene=s)

    def remove_collisions(self, g, removal="model"):
        """Drops the grasps of `propose` that belong to an object below another one, touch something or exceed the limits of the gripper,
        and keeps the best ones per object. removal as in GraspPredictor. Result as in predict, without the refinement."""
        s, pose = self.filter.prepare(g["scene"], removal), np.c_[g["pos"], g["rot"], g["width"]]
        under = np.setdiff1d(s.L[s.L >= 0], s.free)
        k = ~np.isin(g["id"], under)
        out = self._select(s, pose[k], g["score"][k], g["id"][k], self.lim.per_object, 200)
        return dict(self._result(*out), labels=g["labels"], rejected=self._rejected(s, pose, g["score"], g["id"], np.unique(out[2])))

    # ----------------------------------------------------------- prediction
    def predict(self, depth, K, T, area, labels=None, unknown=True):
        """depth [m] (0 = none); K (3, 3); T (3, 4) camera optical frame -> support plane, z up; area (x min, x max, y min, y max) in
        which grasps are wanted; labels: object id per pixel, -1 = none; unknown: also segment what has no label.

        Returns dict of arrays, best first: id, pos (TCP), rot (yaw, lean x, lean y), width, score, approach, opening (unit vectors);
        "labels", the object ids per pixel that were used; and "rejected": the best grasp of every object that has no allowed one, with
        the "reason" (one of REASONS). They show why an object is left out and must not be executed. Objects below another one are only
        listed there with Limits.explain."""
        s = self.filter.scene(depth, K, T, area, labels, unknown)
        make = lambda ids: self.net(s.H, s.L, s.x0, s.y0, CELL, list(ids), self.lim.samples, s.hole)
        pose, p, own = make(s.free)
        raw = pose, p, own
        if self.lim.explain:
            raw = [np.concatenate(v) for v in zip(raw, make(np.setdiff1d(s.L[s.L >= 0], s.free)))]
        out = self._select(s, pose, p, own, 8 if self.lim.along > 0 else self.lim.per_object, 120)
        if self.lim.along > 0 and len(out[1]):
            out = self._refine(s, *out)
        pose, p, own = out
        return dict(self._result(pose, p, own), labels=s.labels, rejected=self._rejected(s, *raw, np.unique(own)))

    @staticmethod
    def _result(pose, p, own):
        R = leaned(pose[:, 3], pose[:, 4:6])
        return dict(id=own, pos=pose[:, :3], rot=pose[:, 3:6], width=pose[:, 6], score=p, approach=R[:, :, 0], opening=R[:, :, 1])

    def _rejected(self, s, pose, p, own, done):
        """Best grasp of every object without an allowed one, and the check it failed."""
        k = ~np.isin(own, done)
        pose, p, own = pose[k], p[k], own[k]
        pose, code = self.filter.check(s, pose, own, p, self.lim.min_score)
        best = [n[np.lexsort((-p[n], code[n] == 1))[0]] for o in np.unique(own) for n in [np.flatnonzero(own == o)]]       # inside the area if possible
        best = np.array(best, int)[np.argsort(-p[best])] if best else np.zeros(0, int)
        return dict(self._result(pose[best], p[best], own[best]), reason=np.array(REASONS)[code[best]])

    def _select(self, s, pose, p, own, per_object, most):
        pose, own, p = self.filter.choose(s, pose, own, p, per_object, most, self.lim.min_score)
        return pose, p, own

    def _refine(self, s, pose, p, own, best=4):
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
            P[:, :, 2] = np.maximum(P[:, :, 2], GROUND)
            return P, self.net.judge(s.H, s.L, s.x0, s.y0, CELL, P.reshape(-1, 7), np.tile(own, len(D)), s.hole).reshape(len(D), -1)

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
        return self._select(s, np.vstack(poses), np.concatenate(ps), np.concatenate(ids), c.per_object, 200)
