# Model card: Grasp RL 1.1.0

| | |
|---|---|
| Task | Choice of grasps for an angular two-jaw gripper from one depth image |
| Networks | Proposal network (2.96 M parameters), value network (0.49 M parameters, learned by reinforcement) |
| File | `weights/grasp_rl.pt`, 13.8 MB |
| SHA-256 | `b4118d558cdadcb69b1e47afe06e2dc897c97c047547d7562fd2c5d18e31d505` |
| Stacking network | in the package [Pick Filter](https://github.com/Evan-github-account/pick-filter), 0.12 M parameters; finds objects below others |
| Licence | Apache-2.0 |

## Intended use

Research, teaching and development of robotic picking from cluttered scenes, with a camera looking down on a flat surface. Commercial use is allowed.

The model is not a safety function. Do not use it as the only protection for people or equipment, and do not use it to grasp people or animals.

## Learning

First stage, only the value network:

| | |
|---|---|
| Method | contextual bandit (episodes of one step), value network fitted to all outcomes |
| Reward | 1 if the object is lifted and carried away, otherwise 0 |
| Experience | 2,000 simulated piles, 47,984 picks in 5 rounds |
| Exploration | half of the picks at random, half by softmax of the values (temperature 0.15) |
| Fit per round | 2,000 steps of AdamW, batch size 1,024, one-cycle schedule, peak rate 6e-4 |
| Start | value network trained on geometric grasp labels |
| Duration | about 30 minutes on a laptop (RTX 3050 Ti, 5 simulation processes), after about 10 minutes to create the piles |

Second stage, both networks, continued from the first:

| | Proposal network | Value network |
|---|---|---|
| Steps | 6,000 | 1,500, the best state on piles kept out of the learning was used |
| Optimiser | AdamW, one-cycle schedule, peak rate 2e-4 | AdamW, one-cycle schedule, peak rate 6e-4 |
| Learns from | grasps that held every time (30 %), its own grasps with a high value (40 %), geometric labels (30 %) | average reward of each grasp |

The experience of the second stage comes from 9,000 simulated piles, with random position errors and recorded movements of a robot arm: about 72,000 grasps tried five times each, 144,000 once and 45,000 two or three times. The last ones come from 4,000 piles with severely damaged, soft and clear objects. The values were adjusted to the success rate in 650 piles kept out of the learning.

There are 83 kinds of objects and random shapes. Before the first stage, the proposal network had been trained on 34 kinds of household objects. The data contains no real images and no personal data.

## Evaluation

1,600 new simulated piles, default settings, with position errors and movements of the simulated robot arm:

| Objects | First stage (1.0.0) | Second stage (1.1.0) |
|---|---|---|
| Household objects and packaging | 92.1 % | 95.6 % |
| Severely damaged | 89.7 % | 93.0 % |
| Damaged, with bags and film | 87.6 % | 92.0 % |
| Damaged, with bags, film and clear items | 86.3 % | 88.2 % |
| Mostly clear packaging | 84.3 % | 89.7 % |
| Everything mixed with construction material | 88.1 % | 91.0 % |
| Construction and demolition material | 92.0 % | 92.8 % |
| Unusual shapes, never used for learning | 88.5 % | 92.4 % |
| **All** | **88.7 % of 8,120** | **92.0 % of 7,806** |

Effect of the first stage alone, on 600 other piles with the gripper alone. Run `python scripts/evaluate.py` to recompute the numbers.

| Objects | Random allowed grasp | Before learning | After learning | Change (95 % interval) | Picks |
|---|---|---|---|---|---|
| Household and packaging | 88.3 % | 88.7 % | 92.6 % | +3.9 (+2.3 to +5.5) points | 1,278 |
| Construction and demolition | 87.3 % | 87.7 % | 89.9 % | +2.2 (+0.5 to +3.7) points | 1,114 |
| Unseen shapes | 85.5 % | 86.5 % | 89.6 % | +3.1 (+1.6 to +4.7) points | 1,635 |
| **All** | 86.9 % | 87.5 % | **90.6 %** | +3.1 (+2.1 to +4.1) points | 4,027 |

On a moving conveyor with a simulated robot arm, first stage only: 210 of 228 picks (92.1 %) before and 222 of 246 (90.2 %) after learning. This is no improvement; the difference is within the uncertainty.

Objects below others, 300 new simulated piles: the stacking network finds 420 of 502 with 156 false alarms among 2,621 other objects; the geometric method finds 334 with 172 false alarms. The test of the first stage was made with the geometric method, the one with 1,600 piles with the network.

## Limitations

- Not tested on a real robot or with real depth images.
- Valid for the gripper geometry described in `pick_filter.AngularGripper`.
- The values are close to the success rate in simulation (mean squared error 0.063). They say nothing certain about a real robot.
- Clear objects are picked less reliably (87.9 %). How a depth camera sees them is only an approximation in the simulation.
- Many robot arms cannot reach all poses with a lean of up to 45°.
- Air cushions, loose film, flat tins, plywood and rings have the lowest success.
