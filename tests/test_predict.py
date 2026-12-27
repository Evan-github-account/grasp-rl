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
    assert np.hypot(g["rot"][:, 1], g["rot"][:, 2]).max() <= np.radians(30) + 1e-6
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
