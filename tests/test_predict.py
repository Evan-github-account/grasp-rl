from pathlib import Path

import numpy as np
import pytest

from grasp_rl import GraspPredictor, Limits

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def net():
    return GraspPredictor(device="cpu")


def run(net, n=1, labels=True):
    s = np.load(ROOT / f"examples/scene_{n}.npz")
    return net.predict(s["depth"].astype(np.float32) / 1000, s["K"], s["T"], s["area"], s["labels"] if labels else None), s


@pytest.mark.parametrize("n", [1, 2, 3])
def test_grasps_respect_the_limits(net, n):
    g, s = run(net, n)
    a = s["area"]
    assert len(np.unique(g["id"])) >= 3
    assert (np.diff(g["score"]) <= 0).all() and g["score"].max() <= 1
    assert np.hypot(g["rot"][:, 1], g["rot"][:, 2]).max() <= np.radians(net.net.max_lean) + 1e-6
    assert g["width"].min() >= .020 and g["width"].max() < .125 and g["pos"][:, 2].min() > 0
    assert (g["pos"][:, 0] >= a[0]).all() and (g["pos"][:, 0] <= a[1]).all()
    assert np.unique(g["id"], return_counts=True)[1].max() <= 3


def test_axes(net):
    g, _ = run(net)
    assert np.allclose(np.linalg.norm(g["approach"], axis=1), 1) and np.allclose((g["approach"] * g["opening"]).sum(1), 0)
    assert np.allclose(np.degrees(np.arccos(-g["approach"][:, 2])), np.degrees(np.hypot(g["rot"][:, 1], g["rot"][:, 2])))


def test_same_input_same_result(net):
    a, b = run(net)[0], run(net)[0]
    assert all(np.array_equal(a[k], b[k]) for k in a if k != "rejected")
    assert all(np.array_equal(a["rejected"][k], b["rejected"][k]) for k in a["rejected"])


def test_depth_only(net):
    assert len(run(net, labels=False)[0]["score"])


def test_vertical_only():
    g, _ = run(GraspPredictor(device="cpu", limits=Limits(max_lean=5)))
    assert np.hypot(g["rot"][:, 1], g["rot"][:, 2]).max() <= np.radians(5) + 1e-6


def test_empty_scene(net):
    s = np.load(ROOT / "examples/scene_1.npz")
    assert len(net.predict(np.zeros(s["depth"].shape), s["K"], s["T"], s["area"])["score"]) == 0


def test_every_object_is_reported():
    from pick_filter import REASONS
    g, _ = run(GraspPredictor(device="cpu", limits=Limits(explain=True)))
    r = g["rejected"]
    assert not set(g["id"]) & set(r["id"]) and len(set(r["id"])) == len(r["id"])
    seen = {int(o) for o in np.unique(g["labels"][g["labels"] >= 0]) if (g["labels"] == o).sum() > 600}
    assert seen <= set(g["id"].tolist()) | set(r["id"].tolist())
    assert set(r["reason"]) <= set(REASONS[1:])


def test_more_samples():
    g, _ = run(GraspPredictor(device="cpu", limits=Limits(samples=96)))
    assert len(np.unique(g["id"])) >= 3 and np.unique(g["id"], return_counts=True)[1].max() <= 3


def test_model_and_filter_on_their_own(net):
    s = np.load(ROOT / "examples/scene_1.npz")
    a = net.propose(s["depth"].astype(np.float32) / 1000, s["K"], s["T"], s["area"], s["labels"])
    assert (np.unique(a["id"], return_counts=True)[1] == net.lim.samples).all() and (np.diff(a["score"]) <= 0).all()
    g = net.remove_collisions(a)
    assert 3 <= len(np.unique(g["id"])) < len(np.unique(a["id"])) and set(g["id"]) | set(g["rejected"]["id"]) == set(a["id"])


def test_removal_can_be_chosen(net):
    geometry, _ = run(net)
    model, _ = run(GraspPredictor(device="cpu", removal="model"))
    none, s = run(GraspPredictor(device="cpu", removal=None))
    assert len(np.unique(model["id"])) >= 3
    assert set(geometry["id"]) | set(model["id"]) <= set(none["id"]) and len(set(none["id"])) > len(set(geometry["id"]))
    assert none["width"].max() < .125 and none["pos"][:, 0].min() >= s["area"][0]            # the limits stay
    with pytest.raises(ValueError):
        GraspPredictor(device="cpu", removal="other")


def test_removal_of_proposals(net):
    s = np.load(ROOT / "examples/scene_2.npz")
    a = net.propose(s["depth"].astype(np.float32) / 1000, s["K"], s["T"], s["area"], s["labels"])
    n = {m: len(np.unique(net.remove_collisions(a, m)["id"])) for m in ("geometry", "model", None)}
    assert 3 <= min(n.values()) and n[None] >= max(n["geometry"], n["model"])


def test_geometry_if_the_stacking_network_is_missing(monkeypatch, tmp_path):
    from pick_filter import stacking
    monkeypatch.setattr(stacking, "WEIGHTS", tmp_path / "missing.pt")
    with pytest.warns(UserWarning, match="using removal=\"geometry\""):
        a, _ = run(GraspPredictor(device="cpu"))
    b, _ = run(GraspPredictor(device="cpu", removal="geometry"))
    assert np.array_equal(a["id"], b["id"]) and np.array_equal(a["pos"], b["pos"])


def test_other_gripper():
    from pick_filter import ParallelGripper
    g, _ = run(GraspPredictor(device="cpu", tool=ParallelGripper(opening=.10)))
    assert len(g["score"]) and g["width"].max() < .10


def test_map_of_the_holes_changes_nothing_until_it_is_trained():
    import torch
    from grasp_rl.model import Discriminator, patches, value_of
    torch.manual_seed(0)
    old = Discriminator().eval()
    new = value_of(old.state_dict(), holes=True).eval()
    assert new.holes and not value_of(old.state_dict()).holes and value_of(new.state_dict()).holes
    H, L, hole = torch.rand(1, 60, 60) * .1, torch.randint(-1, 3, (1, 60, 60)), torch.rand(1, 60, 60) < .3
    pose = torch.tensor([[.12, .12, .03, .4, .1, 0., .06], [.02, .20, .02, 2., 0., .2, .09]])
    a = torch.zeros(2, dtype=torch.long), torch.tensor([0, 1]), pose, 0., 0., .004
    x, e = patches(H, L, *a, hole)
    assert x.shape[1] == 4 and torch.equal(x[:, :3], patches(H, L, *a)[0]) and 0 < x[:, 3].mean() < 1
    with torch.no_grad():
        assert torch.allclose(old(x[:, :3], e), new(x, e), atol=1e-6) and torch.allclose(new(x[:, :3], e), new(x, e), atol=1e-6)
        new.net[0][0].weight[:, 3] += .5
        assert not torch.allclose(old(x[:, :3], e), new(x, e), atol=1e-5)


def test_generator_with_holes_gives_the_same_grasps_until_it_is_trained():
    import torch
    from grasp_rl.model import Generator, generator_of, item_points
    torch.manual_seed(0)
    old = Generator().eval()
    new = generator_of(old.state_dict(), holes=True).eval()
    assert new.holes and generator_of(new.state_dict()).holes and not generator_of(old.state_dict()).holes
    L = -np.ones((60, 60), int)
    L[20:35, 20:40] = 0
    H, hole = np.random.default_rng(0).random((60, 60)).astype(np.float32) * .1, np.random.default_rng(1).random((60, 60)) < .3
    a = [item_points(H, L, 0., 0., .004, np.random.default_rng(0), hole=h)[2] for h in (None, hole)]
    assert a[0].shape[2] == 4 and a[1].shape[2] == 5 and np.array_equal(a[0], a[1][..., :4]) and 0 < a[1][..., 4].mean() < 1
    p, g = [torch.tensor(v) for v in a], [torch.Generator().manual_seed(0) for _ in range(4)]
    base = old.sample(p[0], 8, rng=g[0])
    for net, q, k in ((old, p[1], 1), (new, p[0], 2), (new, p[1], 3)):
        assert torch.allclose(base, net.sample(q, 8, rng=g[k]), atol=1e-4)
    with torch.no_grad():
        new.place[0].weight[:, 4] += .5
        assert not torch.allclose(new.tokens(p[0]), new.tokens(p[1]), atol=1e-4)
