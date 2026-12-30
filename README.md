# Grasp RL

**Reinforcement learning of grasp selection for an angular two-jaw gripper in cluttered scenes**

![License](https://img.shields.io/badge/license-Apache--2.0-blue) ![Python](https://img.shields.io/badge/python-3.9%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-orange)

![Overview](figures/teaser.png)

*From left to right: the depth input shown as height, the proposed actions, the actions that pass the contact checks (up to six per object), and the action with the highest value for each object. Darker blue means a higher value.*

## Abstract

Grasp quality is often learned from geometric labels, which only approximate what happens when the gripper closes. Grasp RL learns it from the outcome of picks instead. A proposal network suggests grasps for every object, the gripper tries them in a physics simulation, and a value network learns which ones succeed. Each pick is one episode of one step: the state is a height map, the action is a grasp, and the reward is 1 if the object is carried away. Learning had two stages. In the first, about 48,000 picks raised the success rate on new scenes from 87.5 % to 90.6 %. The second used about 600,000 picks, a simulated robot arm and far more varied objects, many of them damaged, soft or clear. On 1,600 new piles with such objects, it raised the success rate from 88.7 % to 92.0 %, and the predicted values are now close to the observed success rate. All results come from simulation; the model has not been tested on a real robot.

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

**Figure 1. Learning loop.** The proposal network suggests grasps for each object, and the value network rates them. Chosen grasps are tried in simulation, and the outcomes are stored in a replay buffer. After each round, the value network is fitted to all outcomes so far. The drawing shows the first stage, in which only the value network learns.

**Problem.** Choosing a grasp is treated as a contextual bandit, which is reinforcement learning with episodes of one step:

| Element | Definition |
|---|---|
| State $s$ | height map of the scene, computed from one noisy depth image |
| Action $a$ | grasp $(x, y, z, \psi, \ell_x, \ell_y, w)$: tool centre point, yaw, lean of the approach direction (up to 45°) and width |
| Reward $r$ | 1 if the gripper lifts the object and carries it sideways without losing it, otherwise 0 |
| Value $Q(s, a)$ | estimate of the expected reward, that is, of the probability of success |
| Policy | the allowed action with the highest value for each object |

**Disturbances.** Every simulated pick is executed with a random position error (standard deviation 12 mm along and 6 mm across the conveyor direction, and 6° in yaw). The network therefore learns which grasps still work when the gripper is slightly off.

**Actions.** A diffusion transformer, trained beforehand on geometric grasp labels, proposes 48 grasps per object. The policy can only be as good as these proposals. During the first stage, a randomly shifted copy of each proposal is added, so that actions outside the usual proposals are explored too.

**Removal.** A separate step decides which actions are allowed; see [below](#collision-and-stacking-removal).

**Learning, first stage.** Learning runs for 5 rounds on 400 new piles each, with up to 24 picks per pile. Half of the picks are drawn by a softmax of the current values, the other half at random. After each round, $Q$ is fitted to all outcomes so far:

$$\min_\theta \; \mathbb{E}_{(s,a,r)} \left[ -r \log Q_\theta(s,a) - (1-r) \log (1 - Q_\theta(s,a)) \right]$$

The value network starts from weights that were trained on geometric grasp labels. These weights are the "before learning" baseline of the first stage.

**Learning, second stage.** Both networks continue from the first stage with the outcomes of 9,000 further piles, in which each pick includes a recorded movement of a robot arm to the bin. About 72,000 grasps were tried five times each, 144,000 once, and 45,000 two or three times in 4,000 piles with severely damaged, soft and clear objects. $Q$ is fitted to the average reward of each grasp and then adjusted to the success rate in 650 piles kept out of the learning. The proposal network learns as well: from grasps that held every time (30 %), its own grasps with a high value (40 %) and geometric labels (30 %). Both networks are now told where the camera measured no depth.

![Networks](figures/fig2_networks.png)

**Figure 2. Network layers.** (a) Proposal network: 48 noisy grasps attend to 48 tokens of the object and become clean grasps. (b) One decoder block; the noise level $t$ scales and shifts the normalised features. (c) Value network: every solid is a feature map with its number of channels and its size; C joins the image features with the pose (height, lean along and across the jaws, total lean, opening width). The networks have 2.96 M and 0.49 M parameters.

## Collision and stacking removal

The networks propose and rate grasps for **every** object, including objects that lie under others. Whether a grasp can be executed is decided by a separate step, so that a pick does not disturb the pile. It is the package [Pick Filter](https://github.com/Evan-github-account/pick-filter), which is installed together with this one and can also be used without it. It combines geometric tests with a small network that finds objects below others, and it can be changed or switched off without touching the grasp networks.

![Removal](figures/fig3_removal.png)

**Figure 3. Before and after the removal.** Top: the grasp with the highest value for every object. Bottom: the grasps that remain, and the reason why the other objects have none (marks beyond the edge of the picture are not shown). The predictions in Figure 8 start from other random proposals and are refined as well, so the number of objects can differ.

**Input:** height map, object id per cell, all proposed grasps. **Output:** the grasps that can be executed, and one reason for every object without any.

| Step | Test | Grasp is removed when |
|---|---|---|
| 1. Hidden areas | Cells the camera cannot see get the height of the highest cell beside them | never; this makes the next steps careful |
| 2. Stacking | A small network looks at the heights and outlines around each object. The geometric alternative compares the heights on both sides of its outline | the object lies below another one; geometric: something else is more than 1 cm higher along more than 12 % of the outline |
| 3. Open gripper | Place the fingers and the housing at the grasp and compare them with the height map | the gripper would have to be raised by 12 mm or more to stay clear |
| 4. Limits | Finger tips below the top of the object, opening, lean, score | less than 14 mm deep, an opening outside 20 to 125 mm, a lean over 45°, or a score of 0.02 or less |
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

The first stage used 61 of the kinds below. The groups "Bags, film and pouches" and "Clear packaging", the last six construction items and the severe damage were added in the second stage.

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

**Test on new piles.** Both versions pick every object that has an allowed grasp, each time from the untouched pile, with a random position error and a recorded movement of the simulated robot arm on its way to the bin. There are eight sets of 200 piles that were not used for learning; the settings are the default ones.

| Objects | First stage (1.0.0) | Second stage (1.1.0) |
|---|---|---|
| Household objects and packaging | 92.1 % of 1,177 | 95.6 % of 1,144 |
| The same, many of them severely damaged | 89.7 % of 1,023 | 93.0 % of 991 |
| Damaged, with bags and film | 87.6 % of 966 | 92.0 % of 926 |
| Damaged, with bags and film, bottles and lids often clear | 86.3 % of 929 | 88.2 % of 903 |
| Mostly clear packaging | 84.3 % of 959 | 89.7 % of 930 |
| Everything mixed with construction and demolition material | 88.1 % of 862 | 91.0 % of 813 |
| Construction and demolition material | 92.0 % of 927 | 92.8 % of 898 |
| Unusual shapes, never used for learning | 88.5 % of 1,277 | 92.4 % of 1,201 |
| **All** | **88.7 % of 8,120** | **92.0 % of 7,806** |
| Only the clear objects in all sets | 80.2 % of 804 | 87.9 % of 771 |

The change is +3.3 points (95 % interval +2.5 to +4.2, resampled by pile). The second version finds an allowed grasp for slightly fewer objects, so it makes 4 % fewer picks.

![Results](figures/fig7_results.png)

**Figure 7. Test on new piles.** (a) Success with 95 % confidence intervals. The axis starts at 70 %. (b) Predicted value against the observed success rate, all sets together; groups with fewer than 40 picks are left out. The dashed line is a perfect prediction.

**What the results show.**

- The values can now be read as a rough probability of success in this simulation. Picks with a value above 0.9 (mean 0.97) succeeded in 96 % of the cases, those between 0.8 and 0.9 in 83 % and those between 0.7 and 0.8 in 73 %. The mean squared error fell from 0.108 to 0.063.
- Air cushions (57 %), flat fish tins (68 %), loose film (71 %), plywood (75 %) and rings (76 %) remain the most difficult, with 40 to 67 picks each.
- [Grasp Diffusion](https://github.com/Evan-github-account/grasp-diffusion) 1.2.0 has the same proposal design with a larger second network and reaches 93.3 % on the same piles.

**What the first stage of learning contributed.** This test compares version 1.0.0 with its starting weights, on 200 other piles per set. Both get the same proposals and the same random errors. The gripper alone lifts the object, without the arm, and `removal="geometry"` was used:

| Objects | Random allowed grasp | Before learning | After the first stage | Change (95 % interval) | Picks |
|---|---|---|---|---|---|
| Household and packaging | 88.3 % | 88.7 % | 92.6 % | +3.9 (+2.3 to +5.5) points | 1,278 |
| Construction and demolition | 87.3 % | 87.7 % | 89.9 % | +2.2 (+0.5 to +3.7) points | 1,114 |
| Unseen shapes | 85.5 % | 86.5 % | 89.6 % | +3.1 (+1.6 to +4.7) points | 1,635 |
| **All** | 86.9 % | 87.5 % | **90.6 %** | +3.1 (+2.1 to +4.1) points | 4,027 |

On a moving conveyor with a simulated robot arm, the first stage brought no improvement: 210 of 228 picks (92.1 %) succeeded before and 222 of 246 (90.2 %) after it, a difference within the statistical uncertainty. Version 1.1.0 has not been tested on the conveyor.

![Predictions](figures/fig8_predictions.png)

**Figure 8. Predictions on scenes not used for learning.** Scene 1: mostly clear packaging. Scene 2: bags, film and damaged packaging. Scene 3: construction material. Top: height computed from the depth image. Bottom: the best grasp per object. Objects without a mark have no allowed grasp or lie outside the requested area.

To recompute the tables:

```
python scripts/evaluate.py
```

## Speed

With a GPU, the networks and most of the geometry run on it. Small steps remain on the CPU because they are faster there, such as the median filter and connected regions. Without a GPU everything runs on the CPU. Both ways give the same height maps and grasps in the examples, up to rounding.

One image of the example scenes (12 objects each) takes about 0.08 s on a laptop with an RTX 3050 Ti, everything included; more objects take longer. The stacking network needs about 6 ms of that.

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
| `score` | value Q, 0 to 1; higher is better, close to the success rate in simulation (see [Results](#results)) |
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
results/           outcome of every pick of the tests, learning curve of the first stage
scripts/           evaluation
figures/           all figures (PNG)
tests/             automatic tests
predict.py         command line example
MODEL_CARD.md      intended use, training details, evaluation
```

Run the tests with `pip install -e ".[dev]"` and `python -m pytest`. See [CONTRIBUTING.md](CONTRIBUTING.md) if you want to contribute.

## Limitations

- Not yet tested on a real robot. Friction, weight and depth noise are assumptions of the simulation.
- The piles rest during the tests. The first stage showed no advantage on a moving conveyor, and version 1.1.0 has not been tested there.
- Clear objects are picked less reliably. How the camera sees them is only an approximation in the simulation.
- If no proposal fits an object, a better value network cannot help.
- The camera must look down on a flat surface, and approach directions are limited to 45° from vertical. Many robot arms cannot reach all of these poses; the simulated arm reached 78 % of random poses at 45° and 94 % at 30°.
- The stacking network misses about one in six objects that lie below another one.
- Always check reachability and collisions with your own robot before executing a grasp.
- The learning code is not included, because it needs the simulator that tries the grasps. To train networks with your own labelled images, use [Grasp Diffusion](https://github.com/Evan-github-account/grasp-diffusion#training), which has the same inputs and outputs.

## License

The code, weights, example scenes, results and figures are released under the [Apache License 2.0](LICENSE). You may use, modify and redistribute them, including commercially, if you keep the licence and copyright notices and state your changes. They come without warranty.
