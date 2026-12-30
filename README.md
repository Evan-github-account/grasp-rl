# Grasp RL

**Reinforcement learning of grasp selection for an angular two-jaw gripper in cluttered scenes**

![License](https://img.shields.io/badge/license-Apache--2.0-blue) ![Python](https://img.shields.io/badge/python-3.9%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-orange)

![Overview](figures/teaser.png)

*From left to right: the depth input shown as height, the proposed actions, the actions that pass the contact checks (up to six per object), and the action with the highest value for each object. Darker blue means a higher value.*

## Abstract

Grasp quality is often learned from geometric labels, which only approximate what happens when the gripper closes. Grasp RL learns it from the outcome of picks instead. A fixed proposal network suggests grasps for every object, the gripper tries them in a physics simulation, and a value network learns which ones succeed. Each pick is one episode of one step: the state is a height map, the action is a grasp, and the reward is 1 if the object is carried away. After about 48,000 simulated picks, the success rate on new scenes rose from 87.5 % to 90.6 %, and the error of the predicted values fell clearly, although the values remain too confident. In a smaller test with a simulated robot arm and a moving conveyor, learning brought no improvement (92.1 % before, 90.2 % after, within the uncertainty). All results come from simulation; the model has not been tested on a real robot.

## Contents

[Installation](#installation) · [Quick start](#quick-start) · [Method](#method) · [Collision and stacking removal](#collision-and-stacking-removal) · [Training objects](#training-objects) · [Results](#results) · [Speed](#speed) · [Interface](#interface) · [Supported grippers](#supported-grippers) · [Repository](#repository) · [Limitations](#limitations) · [License](#license)

## Installation

Requires Python 3.9 or newer. For a GPU, first install the matching build of [PyTorch](https://pytorch.org/get-started/locally/). Then run this in the repository folder:

```
pip install -e .
```

This also installs [Pick Filter](https://github.com/Evan-github-account/pick-filter) from GitHub, so [git](https://git-scm.com) is needed. The weights are included in `weights/`.

## Quick start

```
python predict.py examples/scene_1.npz
python predict.py examples/scene_1.npz --depth-only
```

The first command uses the object outlines stored with the scene. The second finds the objects in the depth image itself. Both print the best grasps and draw them to `result.png`. A GPU is used when available; the CPU also works.

```python
from grasp_rl import GraspPredictor

net = GraspPredictor()
grasps = net.predict(depth, K, T, area, labels)
print(grasps["pos"][0], grasps["approach"][0], grasps["score"][0])
```

The arguments and results are described in [Interface](#interface).

## Method

![Learning loop](figures/fig1_learning_loop.png)

**Figure 1. Learning loop.** The proposal network suggests grasps for each object, and the value network rates them. Chosen grasps are tried in simulation, and the outcomes are stored in a replay buffer. After each round, the value network is fitted to all outcomes so far. Only the value network learns.

**Problem.** Choosing a grasp is treated as a contextual bandit, which is reinforcement learning with episodes of one step:

| Element | Definition |
|---|---|
| State $s$ | height map of the scene, computed from one noisy depth image |
| Action $a$ | grasp $(x, y, z, \psi, \ell_x, \ell_y, w)$: tool centre point, yaw, lean of the approach direction (up to 30°) and width |
| Reward $r$ | 1 if the gripper lifts the object and carries it sideways without losing it, otherwise 0 |
| Value $Q(s, a)$ | estimate of the expected reward, that is, of the probability of success |
| Policy | the allowed action with the highest value for each object |

**Disturbances.** Every simulated pick is executed with a random position error (standard deviation 12 mm along and 6 mm across the conveyor direction, and 6° in yaw). The network therefore learns which grasps still work when the gripper is slightly off.

**Actions.** A diffusion transformer, trained beforehand on geometric grasp labels, proposes 48 grasps per object. It is not changed by the reinforcement learning, so the policy can only be as good as its proposals. During learning, a randomly shifted copy of each proposal is added, so that actions outside the usual proposals are explored too.

**Removal.** A separate step decides which actions are allowed; see [below](#collision-and-stacking-removal).

**Learning.** Learning runs for 5 rounds on 400 new piles each, with up to 24 picks per pile. Half of the picks are drawn by a softmax of the current values, the other half at random. After each round, $Q$ is fitted to all outcomes so far:

$$\min_\theta \; \mathbb{E}_{(s,a,r)} \left[ -r \log Q_\theta(s,a) - (1-r) \log (1 - Q_\theta(s,a)) \right]$$

The value network starts from weights that were trained on geometric grasp labels. These weights are the "before learning" baseline in the results.

![Networks](figures/fig2_networks.png)

**Figure 2. Network layers.** (a) Proposal network: 48 noisy grasps attend to 48 tokens of the object and become clean grasps. (b) One decoder block; the noise level $t$ scales and shifts the normalised features. (c) Value network: every solid is a feature map with its number of channels and its size; C joins the image features with the pose (height, lean along and across the jaws, total lean, opening width). The networks have 2.96 M and 0.49 M parameters.

## Collision and stacking removal

The networks propose and rate grasps for **every** object, including objects that lie under others. Whether a grasp can be executed is decided by a separate step, so that a pick does not disturb the pile. It is the package [Pick Filter](https://github.com/Evan-github-account/pick-filter), which is installed together with this one and can also be used without it. It combines geometric tests with a small network that finds objects below others, and it can be changed or switched off without touching the grasp networks.

![Removal](figures/fig3_removal.png)

**Figure 3. Before and after the removal.** Top: the grasp with the highest value for every object. Bottom: the grasps that remain, and the reason why the other objects have none (marks beyond the edge of the picture are not shown). The predictions in Figure 9 start from other random proposals and are refined as well, so the number of objects can differ.

**Input:** height map, object id per cell, all proposed grasps. **Output:** the grasps that can be executed, and one reason for every object without any.

| Step | Test | Grasp is removed when |
|---|---|---|
| 1. Hidden areas | Cells the camera cannot see get the height of the highest cell beside them | never; this makes the next steps careful |
| 2. Stacking | A small network looks at the heights and outlines around each object. The geometric alternative compares the heights on both sides of its outline | the object lies below another one; geometric: something else is more than 1 cm higher along more than 12 % of the outline |
| 3. Open gripper | Place the fingers and the housing at the grasp and compare them with the height map | the gripper would have to be raised by 12 mm or more to stay clear |
| 4. Limits | Finger tips below the top of the object, opening, lean, score | less than 14 mm deep, an opening outside 20 to 125 mm, a lean over 30°, or a score of 0.02 or less |
| 5. Closing | Follow the finger tips from open to closed | a finger would sweep into another object |
| 6. Duplicates | Keep the highest scores | two better grasps lie within 25 mm, or the object already has 3 |

The two parts can be used on their own:

```python
proposals = net.propose(depth, K, T, area, labels)     # networks only: every object, every grasp
grasps = net.remove_collisions(proposals)              # without the grasp networks
print(grasps["rejected"]["id"], grasps["rejected"]["reason"])
```

`predict` runs both.

**Choosing the method.** `GraspPredictor` has an option for this step:

```python
net = GraspPredictor(removal="model")        # default: a small network finds objects below others
net = GraspPredictor(removal="geometry")     # heights beside the outline are compared instead
net = GraspPredictor(removal=None)           # no stacking and contact tests; only area, lean, width, depth, score and duplicates
```

The contact tests (steps 3 and 5) are geometric in both methods. If the network cannot be loaded, a warning is given and `"geometry"` is used. With `None`, a returned grasp may collide with other objects or belong to an object below another one, so use it only with a check of your own. On the command line: `python predict.py examples/scene_1.npz --removal geometry`.

![Stacking network](figures/fig4_stacking_network.png)

**Figure 4. Stacking network.** Input: five maps around each object, namely its height relative to the object and above the ground, the outline of the object, the outlines of the others, and cells without depth (three are shown). Every solid is a feature map with its number of channels and its size. Right: two objects of an example scene (blue) with their neighbours (orange).

The network has 0.12 M parameters. It was trained on 27,867 objects in 2,750 simulated piles. The contact forces in the simulator gave the labels: an object lies below another one if it carries more than 20 % of the other's weight. The test uses 300 new piles, and the unusual shapes in it were never used for training:

| Objects | Found by geometry | Found by the model | False alarms, geometry | False alarms, model |
|---|---|---|---|---|
| Household and packaging | 93 of 147 | 116 of 147 | 89 of 938 | 77 of 938 |
| Construction and demolition | 148 of 212 | 191 of 212 | 41 of 778 | 37 of 778 |
| Unusual shapes | 93 of 143 | 113 of 143 | 42 of 905 | 42 of 905 |
| **All** | **334 of 502 (67 %)** | **420 of 502 (84 %)** | **172 of 2,621 (6.6 %)** | **156 of 2,621 (6.0 %)** |

The model misses half as many objects. It still misses about one in six, because one view from above does not always show what lies on what.

**Does the pile stay in place?** In 180 further simulated piles, the best grasp of every object was executed from the untouched pile, with position errors:

| | No removal | Geometry | Model |
|---|---|---|---|
| Another object moved by more than 5 cm | 26.7 % | 14.3 % | 13.0 % |
| Another object taken along | 2.8 % | 0 % | 0 % |
| Successful picks | 82.3 % | 89.0 % | 89.3 % |
| Objects with a grasp left | 1,671 | 1,206 | 1,176 |

The success rate of the two methods is not measurably different. The grasps came from the networks of [Grasp Diffusion](https://github.com/Evan-github-account/grasp-diffusion) 1.0.0; details and data are in the repository of Pick Filter.

## Training objects

The piles contain 5 to 16 objects: more than half are household objects and packaging, about 30 % are construction and demolition material, and the rest are random shapes without any real counterpart.

> **Next version.** The published weights were trained with 61 kinds of objects, without the groups "Bags, film and pouches" and "Clear packaging", without the last six construction items and without severe damage. The networks for the full set are being trained. Figures 2, 5 and 6 show the next version; its networks also see where the camera measured no depth. All results in this README belong to the published weights.

| Group | Objects |
|---|---|
| Household and packaging (49 kinds) | bottles, jugs, cans, tins, jars, cartons, boxes, trays, cups, mugs, buckets, bags, tubes, lids, film, pans, hangers and others |
| Bags, film and pouches (8 kinds) | plastic bag, balled bag, tied bag, film sheet, twisted film, air cushion, pouch, straw |
| Clear packaging (8 kinds) | cup lid, dome lid, bowl lid, clear cup, clear bowl, salad box, fruit tray, blister pack; bottles, lids and bags of the other groups are often clear as well |
| Construction and demolition (18 kinds) | timber beam, plank, plywood, broken lath, stone, concrete, brick, tile, gypsum board, foam block, foam corner, PVC pipe, construction film, cement sack, cable, conduit, sheet metal, insulation wool |
| Random shapes | one to four joined random bodies |

![Training objects](figures/fig5_training_objects.png)

**Figure 5. All 83 kinds of training objects and seven examples of random shapes,** not to scale. The prints are generic and show no real brands.

**Weight.** The weight of construction material follows from its volume and density. It ranges from about 3 g for small foam pieces to more than 1.5 kg for bricks.

**Random deformation as data augmentation.** No two objects are the same. Every object gets random proportions, a random size and a random bend, twist, taper and up to three dents. Soft materials deform strongly; stone, glass and thick steel hardly at all. Soft objects also give way between the jaws.

**Severe damage.** On top of that, many objects are folded (a cup lid by 90°, for example), flattened, wrung, buckled, crumpled or torn, often in several ways at once. What happens depends on the material. Stone, brick and glass are left out.

![Deformation](figures/fig6_deformation.png)

**Figure 6. Severe damage.** Left: the undeformed object. Right: examples of severe damage as used in the training piles, to the same scale within each row.

## Results

The learning and all picking tests used `removal="geometry"`; Figure 9 shows the default, `removal="model"`.

![Learning curve](figures/fig7_learning.png)

**Figure 7. Learning curve** on 150 test piles per set that were not used for learning. (a) Success of the policy; the bands show one standard error. (b) Mean squared error of the predicted value (Brier score); lower is better. The first point is the state before learning.

**Final test.** The final comparison uses 200 new piles per set that were used for nothing else. The policy picks every object that has an allowed grasp, each time from the untouched pile. Both versions get the same proposals and the same random errors.

| Objects | Random allowed grasp | Before learning | After learning | Change (95 % interval) | Picks |
|---|---|---|---|---|---|
| Household and packaging | 88.3 % | 88.7 % | 92.6 % | +3.9 (+2.3 to +5.5) points | 1,278 |
| Construction and demolition | 87.3 % | 87.7 % | 89.9 % | +2.2 (+0.5 to +3.7) points | 1,114 |
| Unseen shapes | 85.5 % | 86.5 % | 89.6 % | +3.1 (+1.6 to +4.7) points | 1,635 |
| **All** | 86.9 % | 87.5 % | **90.6 %** | +3.1 (+2.1 to +4.1) points | 4,027 |

![Results](figures/fig8_results.png)

**Figure 8. Final test.** (a) Success with 95 % confidence intervals. The axis starts at 70 %. (b) Predicted value against the observed success rate, all sets together; groups with fewer than 25 picks are left out. The dashed line is a perfect prediction.

"Unseen shapes" are ten unusual shapes such as rings, cones, elbows and stars that were never used for learning.

**Picking from a moving conveyor with a simulated robot arm.** Both versions ran in the same 14 scenes of 25 s, which mix all three groups:

| Objects | Before learning | After learning |
|---|---|---|
| Household and packaging | 123 of 139 | 120 of 133 |
| Construction and demolition | 37 of 38 | 47 of 50 |
| Unseen shapes | 50 of 51 | 55 of 63 |
| **All** | **210 of 228 (92.1 %)** | **222 of 246 (90.2 %)** |

Here learning did **not** improve the success rate. The difference of −1.9 points (95 % interval −5.5 to +2.6) is within the statistical uncertainty. On the conveyor, the planner chooses which object to pick and also weighs the time of each pick, which was not part of the learning.

**What the results show.**

- Most of the success comes from the proposals and the contact checks: a random allowed grasp already succeeds in 86.9 % of the picks. Before learning, the network chose hardly better than that.
- Learning removed about 25 % of the remaining failures.
- The value after learning separates good from risky picks, but it is too confident and should not be read as an exact probability. Of the 3,921 picks with a value of at least 0.8 (mean 1.00), 92.0 % succeeded. Of the 58 picks with a value below 0.2 (mean 0.05), 29.3 % succeeded.
- Some objects did not improve. Rings (62.8 % after learning, 64.3 % before) and plywood (67.4 % after, 74.4 % before) remain the most difficult; with 129 and 43 picks, these two changes are within the statistical uncertainty.

![Predictions](figures/fig9_predictions.png)

**Figure 9. Predictions on scenes not used for learning.** Scene 1: mostly clear packaging. Scene 2: bags, film and damaged packaging. Scene 3: construction material. The published weights were trained without most of these damaged, soft and clear objects. Top: height computed from the depth image. Bottom: the best grasp per object. Objects without a mark have no allowed grasp or lie outside the requested area.

To recompute the table:

```
python scripts/evaluate.py
```

## Speed

With a GPU, the networks and most of the geometry run on it. Small steps remain on the CPU because they are faster there, such as the median filter and connected regions. Without a GPU everything runs on the CPU. Both ways give the same height maps and grasps in the examples, up to rounding.

One image takes about 0.12 s on a laptop with an RTX 3050 Ti, everything included, measured on three earlier example scenes. The stacking network needs about 6 ms of that.

## Interface

`GraspPredictor(weights, device, limits, removal="model", tool=None).predict(depth, K, T, area, labels=None, unknown=True)`

| Input | Meaning |
|---|---|
| `depth` | (h, w), metres, 0 = no measurement |
| `K` | (3, 3) camera matrix |
| `T` | (3, 4) transform from the camera's optical frame to the support plane, z up, plane at z = 0 |
| `area` | (x min, x max, y min, y max) in which grasps are wanted, metres |
| `labels` | optional (h, w), object id per pixel, −1 = none |
| `unknown` | also find objects without a label in the depth image |

| Output, best first | Meaning |
|---|---|
| `pos` | tool centre point, metres |
| `rot` | yaw and lean x, y, radians |
| `approach`, `opening` | unit vectors: approach direction and jaw opening direction |
| `width` | opening between the finger tips at contact, metres |
| `score` | value Q, 0 to 1; higher is better, but too confident (see [Results](#results)) |
| `id` | object the grasp belongs to |
| `labels` | the object id per pixel that was used (not sorted) |
| `rejected` | best grasp of every object without an allowed one, with the `reason`; must not be executed. Objects below another one are only listed with `Limits(explain=True)`, because generating grasps for them takes time |

`Limits(min_score=0.8)` returns only grasps with a value of at least 0.8. `Limits` also sets the largest lean, the range of widths and the number of grasps generated (`samples`) and returned (`per_object`) per object.

## Supported grippers

The model was trained and tested in simulation with an **angular gripper**: two jaws that swing about fixed shafts, with a maximum opening of about 17 cm. A **parallel gripper** can use the same output format, but this has not been tested. The learned values depend on the shape and motion of the gripper, so another gripper needs new learning. The contact checks use `pick_filter.AngularGripper`; for another shape use `GraspPredictor(tool=...)`, for example with `pick_filter.ParallelGripper`.

## Repository

```
grasp_rl/          networks, prediction, drawing (collision and stacking removal: package pick-filter)
weights/           learned weights
examples/          three simulated scenes that were not used for learning
results/           learning curve and outcome of every pick of the final test
scripts/           evaluation
figures/           all figures (PNG)
tests/             automatic tests
predict.py         command line example
MODEL_CARD.md      intended use, training details, evaluation
```

Run the tests with `pip install -e ".[dev]"` and `python -m pytest`. See [CONTRIBUTING.md](CONTRIBUTING.md) if you want to contribute.

## Limitations

- Not yet tested on a real robot. Friction, weight and depth noise are assumptions of the simulation.
- Learning used the gripper alone on a resting pile. Its advantage there was not confirmed with a simulated robot arm and a moving conveyor.
- Only the choice among proposals is learned. If no proposal fits an object, learning cannot help.
- The camera must look down on a flat surface, and approach directions are limited to 30° from vertical.
- The stacking network misses about one in six objects that lie below another one.
- Always check reachability and collisions with your own robot before executing a grasp.
- The learning code is not included, because it needs the simulator that tries the grasps. To train networks with your own labelled images, use [Grasp Diffusion](https://github.com/Evan-github-account/grasp-diffusion#training), which has the same inputs and outputs.

## License

The code, weights, example scenes, results and figures are released under the [Apache License 2.0](LICENSE). You may use, modify and redistribute them, including commercially, if you keep the licence and copyright notices and state your changes. They come without warranty.
