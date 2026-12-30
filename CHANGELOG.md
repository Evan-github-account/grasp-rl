# Changelog

## 1.1.0

- **New weights.** Second stage of learning with 9,000 further simulated piles, a simulated robot arm and 83 instead of 61 kinds of objects, many severely damaged, soft or clear. On 1,600 new piles, 92.0 % of the picks succeed; version 1.0.0 reaches 88.7 % on the same piles. The predicted values are much closer to the success rate.
- The proposal network learned as well. Both networks are told where the camera measured no depth.
- Grasps lean up to 45° instead of 30°. Use `Limits(max_lean=30)` for the former range.
- New test with eight kinds of piles; `scripts/evaluate.py` recomputes the numbers.
- New example scenes with clear packaging, bags and damaged objects; the figures of networks, removal, stacking and predictions are redrawn with them.
- New architecture figures, drawn from the real data of one object, and one style for all figures.
- New test on a moving conveyor with a simulated robot arm; learning brought no improvement there.
- Clearer description of the proposal network; neutral class name `PolicyNetworks`.
- Geometry (height map, raised areas, contact checks) runs on the GPU when there is one, with the same results; CPU otherwise.
- The collision and stacking removal is a separate step now: `propose` (networks) and `remove_collisions` (geometry). `predict` also reports why an object has no grasp; with `Limits(explain=True)` also for objects below others.
- `Limits.samples` sets the number of grasps generated per object.
- Grasps with exactly the same value are always returned in the same order.
- New option `GraspPredictor(removal=...)`: `"model"` (new default) finds objects below others with a small network, `"geometry"` works as before, `None` switches the stacking and contact tests off. The model misses half as many of these objects.
- The collision and stacking removal moved to the package [Pick Filter](https://github.com/Evan-github-account/pick-filter), which is installed automatically. `GraspPredictor(removal=...)` works as before; it falls back to `"geometry"` with a warning if the stacking network cannot be loaded.
- New option `GraspPredictor(tool=...)` for other grippers. `Limits.top_only` is gone; use `removal=None`. The reason for a grasp that leans too far is now "lean" instead of "low score".
- About 20 % faster on a GPU: nothing is computed twice during the denoising steps and the checks. The grasps are the same up to rounding.
- Removed the scripts that drew the figures.
- Installs Pick Filter 1.1.1. The results for the gripper are the same.
- The code can tell the networks where the camera measured no depth, as happens on clear objects. The published weights do not use this yet; their results stay the same.
- Weights can store the largest lean they were trained for. The published weights stay at 30°.
- README: objects and severe damage of the next version, marked as such; new figures of the objects, the damage and the network layers.

## 1.0.0

- First release: learned weights, inference code, example scenes, test results and figures.
