# Model card: Grasp RL 1.0

| | |
|---|---|
| Task | Choice of grasps for an angular two-jaw gripper from one depth image |
| Networks | Proposal network (2.96 M parameters, fixed), value network (0.49 M parameters, learned by reinforcement) |
| File | `weights/grasp_rl.pt`, 13.8 MB |
| SHA-256 | `fc3858f15c850a94a27e758e8693fd043c3a6af88325d76a36ea1ec848b9fe27` |
| Stacking network | `weights/stacking.pt`, 0.12 M parameters, 0.5 MB; finds objects below others, see the [README](README.md#collision-and-stacking-removal) |
| Licence | Apache-2.0 |

## Intended use

Research, teaching and development of robotic picking from cluttered scenes, with a camera looking down on a flat surface. Commercial use is allowed.

The model is not a safety function. Do not use it as the only protection for people or equipment, and do not use it to grasp people or animals.

## Learning

| | |
|---|---|
| Method | contextual bandit (episodes of one step), value network fitted to all outcomes |
| Reward | 1 if the object is lifted and carried away, otherwise 0 |
| Experience | 2,000 simulated piles, 47,984 picks in 5 rounds |
| Exploration | half of the picks at random, half by softmax of the values (temperature 0.15) |
| Fit per round | 2,000 steps of AdamW, batch size 1,024, one-cycle schedule, peak rate 6e-4 |
| Start | value network trained on geometric grasp labels |
| Duration | about 30 minutes on a laptop (RTX 3050 Ti, 5 simulation processes), after about 10 minutes to create the piles |

The proposal network was trained earlier on 34 kinds of household objects, without construction material. The data contains no real images and no personal data.

## Evaluation

600 new simulated piles with random position errors. Run `python scripts/evaluate.py` to recompute the numbers.

| Objects | Random allowed grasp | Before learning | After learning | Change (95 % interval) | Picks |
|---|---|---|---|---|---|
| Household and packaging | 88.3 % | 88.7 % | 92.6 % | +3.9 (+2.3 to +5.5) points | 1,278 |
| Construction and demolition | 87.3 % | 87.7 % | 89.9 % | +2.2 (+0.5 to +3.7) points | 1,114 |
| Unseen shapes | 85.5 % | 86.5 % | 89.6 % | +3.1 (+1.6 to +4.7) points | 1,635 |
| **All** | 86.9 % | 87.5 % | **90.6 %** | +3.1 (+2.1 to +4.1) points | 4,027 |

On a moving conveyor with a simulated robot arm: 210 of 228 picks (92.1 %) before and 222 of 246 (90.2 %) after learning. This is no improvement; the difference is within the uncertainty.

Objects below others, 300 new simulated piles: the stacking network finds 420 of 502 with 156 false alarms among 2,621 other objects; the geometric method finds 334 with 172 false alarms. The picking tests above were made with the geometric method.

## Limitations

- Not tested on a real robot or with real depth images.
- Valid for the gripper geometry described in `grasp_rl/gripper.py`.
- The values are too confident: picks with a value of at least 0.8 succeeded in 92.0 % of the cases in simulation. They say nothing certain about a real robot.
- Rings and thin, flat pieces such as plywood have the lowest success.
