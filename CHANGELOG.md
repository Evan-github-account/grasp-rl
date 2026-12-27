# Changelog

## Unreleased

- New architecture figures, drawn from the real data of one object, and one style for all figures.
- New test on a moving conveyor with a simulated robot arm; learning brought no improvement there.
- Clearer description of the proposal network; neutral class name `PolicyNetworks`.
- Geometry (height map, raised areas, contact checks) runs on the GPU when there is one, with the same results; CPU otherwise.
- Removed the scripts that drew the figures.

## 1.0.0

- First release: learned weights, inference code, example scenes, test results and figures.
