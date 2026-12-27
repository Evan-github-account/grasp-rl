"""Predict grasps for one recorded scene and draw them.

    python predict.py examples/scene_1.npz                 uses the object outlines in the file
    python predict.py examples/scene_1.npz --depth-only    finds the objects in the depth image itself
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from grasp_rl import GraspPredictor
from grasp_rl.draw import draw_grasps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", help=".npz with depth [mm], K, T, area and optionally labels, rgb")
    ap.add_argument("--depth-only", action="store_true")
    ap.add_argument("--device", choices=["cuda", "cpu"])
    ap.add_argument("--removal", choices=["model", "geometry", "none"], default="model", help="how grasps blocked by a pile are removed")
    ap.add_argument("--out", default="result.png")
    a = ap.parse_args()
    s = np.load(a.scene)
    depth = s["depth"].astype(np.float32) / 1000
    net = GraspPredictor(device=a.device, removal=None if a.removal == "none" else a.removal)
    start = time.time()
    g = net.predict(depth, s["K"], s["T"], s["area"], None if a.depth_only or "labels" not in s else s["labels"])
    print(f"{len(g['score'])} grasps on {len(np.unique(g['id']))} objects, {1000 * (time.time() - start):.0f} ms on {net.net.dev} (first call)")
    print("object  score  x [m]   y [m]   z [m]   yaw [deg]  lean [deg]  width [mm]")
    for i in range(min(10, len(g["score"]))):
        p, r = g["pos"][i], g["rot"][i]
        print(f"{g['id'][i]:6d}  {g['score'][i]:.2f}  {p[0]:6.3f}  {p[1]:6.3f}  {p[2]:6.3f}  {np.degrees(r[0]) % 180:9.0f}  {np.degrees(np.hypot(r[1], r[2])):10.0f}  {1000 * g['width'][i]:10.0f}")
    rgb = s["rgb"] if "rgb" in s else cv2.cvtColor(cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U), cv2.COLOR_GRAY2RGB)
    cv2.imencode(".png", draw_grasps(rgb, g, s["K"], s["T"])[..., ::-1])[1].tofile(a.out)
    print("drawn:", Path(a.out).resolve())


if __name__ == "__main__":
    main()
