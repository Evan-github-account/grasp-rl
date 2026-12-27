# Changelog

## Unreleased

- New architecture figures, drawn from the real data of one object, and one style for all figures.
- New test on a moving conveyor with a simulated robot arm; learning brought no improvement there.
- Clearer description of the proposal network; neutral class name `PolicyNetworks`.
- Geometry (height map, raised areas, contact checks) runs on the GPU when there is one, with the same results; CPU otherwise.
- The collision and stacking removal is a separate step now: `propose` (networks) and `remove_collisions` (geometry). `predict` also reports why an object has no grasp; with `Limits(explain=True)` also for objects below others.
- `Limits.samples` sets the number of grasps generated per object.
- Grasps with exactly the same value are always returned in the same order.
- New option `GraspPredictor(removal=...)`: `"model"` (new default) finds objects below others with a small network, `"geometry"` works as before, `None` switches the stacking and contact tests off. The model misses half as many of these objects.
- Removed the scripts that drew the figures.

## 1.0.0

- First release: learned weights, inference code, example scenes, test results and figures.
