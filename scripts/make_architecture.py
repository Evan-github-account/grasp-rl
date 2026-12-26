"""Draws the two architecture figures from the real data of one object in examples/ (needs matplotlib).

    python scripts/make_architecture.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

import grasp_rl as pkg
from grasp_rl import model as m
from grasp_rl.draw import colour, draw_grasps, project

RL = pkg.__name__ == "grasp_rl"
INK, SUB, LINE = "#1b1b1b", "#5f6368", "#3c4043"
BLUE, ORANGE, GREEN, PURPLE, GREY = ("#dae8fc", "#6c8ebf"), ("#ffe6cc", "#d79b00"), ("#d5e8d4", "#82b366"), ("#e1d5e7", "#9673a6"), ("#f5f5f5", "#8a8a8a")
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "mathtext.fontset": "stix",
                     "font.size": 8, "text.color": INK, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": .05})


# ------------------------------------------------------------------ drawing
def canvas(w, h, inches=10.):
    f, ax = plt.subplots(figsize=(inches, inches * h / w))
    f.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, w), ax.set_ylim(0, h), ax.set_aspect("equal"), ax.axis("off")
    return f, ax


def text(ax, x, y, t, size=8., c=INK, **k):
    ax.text(x, y, t, fontsize=size, color=c, **{**dict(ha="center", va="center", linespacing=1.2), **k})


def block(ax, x, y, w, h, t, c, size=8., sub="", rot=0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.7", fc=c[0], ec=c[1], lw=1.1, zorder=3))
    text(ax, x + w / 2, y + h / 2 + (1.5 if sub else 0), t, size, rotation=rot, zorder=4)
    if sub:
        text(ax, x + w / 2, y + h / 2 - 1.7, sub, size - 1.4, SUB, zorder=4)


def trapezoid(ax, x, y, w, h, t, c, end=.5, size=8.):
    """Encoder: gets narrower to the right."""
    d = h * (1 - end) / 2
    ax.add_patch(Polygon([(x, y), (x, y + h), (x + w, y + h - d), (x + w, y + d)], fc=c[0], ec=c[1], lw=1.1, joinstyle="round", zorder=3))
    text(ax, x + w / 2, y + h / 2, t, size, zorder=4)


def arrow(ax, *p, c=LINE, dash=False, lw=1.1, z=5):
    ls = (0, (3, 2)) if dash else "-"
    for a, b in zip(p[:-2], p[1:-1]):
        ax.plot(*zip(a, b), color=c, lw=lw, ls=ls, solid_capstyle="round", zorder=z)
    ax.add_patch(FancyArrowPatch(p[-2], p[-1], arrowstyle="-|>,head_length=3.2,head_width=1.7", lw=lw, color=c, ls=ls, shrinkA=0, shrinkB=0, zorder=z))


def tokens(ax, x, y, n, c, s=2., gap=.55, dots=True):
    """Column of token squares from y upwards, with dots in the middle for those that are not drawn."""
    for i in range(n):
        if dots and i == n // 2:
            [ax.add_patch(Circle((x + s / 2, y + i * (s + gap) + s / 2 + k * .62), .19, fc=c[1], ec="none", zorder=4)) for k in (-1, 0, 1)]
            continue
        ax.add_patch(Rectangle((x, y + i * (s + gap)), s, s, fc=c[0], ec=c[1], lw=.9, zorder=3))
    return y + n * (s + gap) - gap


def picture(ax, im, x, y, w, frame=LINE, lw=.8, z=3, **k):
    h = w * im.shape[0] / im.shape[1]
    ax.imshow(im, extent=(x, x + w, y, y + h), zorder=z, interpolation="antialiased", **k)
    ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=frame, lw=lw, zorder=z + .1))
    ax.set_xlim(*ax._lim[0]), ax.set_ylim(*ax._lim[1])
    return h


def volume(ax, x, y, w, h, d, c):
    """Feature maps as a solid: w = channels, h and d = size of the map."""
    k = .42 * d
    f = np.array(to_rgb(c[0]))
    for p, s in (([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], 1.), ([(x, y + h), (x + w, y + h), (x + w + k, y + h + k), (x + k, y + h + k)], 1.04), ([(x + w, y), (x + w + k, y + k), (x + w + k, y + h + k), (x + w, y + h)], .9)):
        ax.add_patch(Polygon(p, fc=np.clip(f * s, 0, 1), ec=c[1], lw=.9, joinstyle="round", zorder=3))
    return x + w + k


# ------------------------------------------------------------------ data of one object
net = pkg.GraspPredictor(device="cpu")
s = np.load(f"examples/scene_{2}.npz")
depth, K, T = s["depth"] / np.float32(1000), s["K"], s["T"]
g = net.predict(depth, K, T, s["area"], s["labels"])
H, hole, L, x0, y0 = net.height_map(depth, g["labels"], K, T, s["area"])
middle = project(g["pos"], K, T) - np.array(depth.shape[::-1]) / 2
item = int(g["id"][np.argsort(np.abs(middle).max(1), kind="stable")[3]])      # an object near the middle of the image
ids, cen, pts = m.item_points(H, L, x0, y0, .004, np.random.default_rng(0), ids=[item])
gen, dis = net.net.gen, net.net.dis
with torch.no_grad():
    mem = gen.tokens(torch.from_numpy(pts))
    x, ts, steps = torch.randn(1, m.SAMPLES, 8, generator=torch.Generator().manual_seed(0)), torch.linspace(1, 0, m.SAMPLE_STEPS + 1), []
    for a, b in zip(ts[:-1], ts[1:]):
        steps.append(x)
        c = gen(x, a.expand(1), mem).clamp(-6, 6)
        A, B = m.alpha_bar(a), m.alpha_bar(b)
        x = B.sqrt() * c + (1 - B).sqrt() * (x - A.sqrt() * c) / (1 - A).sqrt() if b > 0 else c
    steps = [m.decode(v, torch.from_numpy(cen)[:, None])[0] for v in steps + [x]]
    zero = torch.zeros(m.SAMPLES, dtype=torch.long)
    patch, _ = m.patches(torch.from_numpy(H)[None], torch.from_numpy(L.astype(np.int64))[None], zero, zero + item, steps[-1], x0, y0, .004)
    q = torch.sigmoid(dis(*m.patches(torch.from_numpy(H)[None], torch.from_numpy(L.astype(np.int64))[None], zero, zero + item, steps[-1], x0, y0, .004))).numpy()
order = np.argsort(-q)
rgb, up = s["rgb"], 3
px = project(np.c_[cen, [.02]], K, T)[0]
half = 62                                                           # pixels around the object
cx, cy = (int(np.clip(v, half, n - half)) for v, n in zip(px, rgb.shape[1::-1]))
CROP = np.s_[(cy - half) * up:(cy + half) * up, (cx - half) * up:(cx + half) * up]
AREA = np.s_[:, 140:500]


def grasps(P, score, k=None):
    P = P.numpy().astype(float) if torch.is_tensor(P) else P
    R, o = pkg.gripper.tool_axes(P[:, 3:6]), np.argsort(-score, kind="stable")[:k]
    return dict(pos=P[o, :3], width=P[o, 6], score=score[o], id=np.arange(len(o)), approach=R[o][:, :, 0], opening=R[o][:, :, 1])


def crop(P, score, k=None, soft=.55):
    base = np.uint8(255 - (255 - rgb.astype(float)) * soft)
    return draw_grasps(base, grasps(P, score, k), K, T, scale=up)[CROP]


def depth_picture():
    d = np.where(depth > 0, depth, np.nan)
    lo, hi = np.nanpercentile(d[AREA], (2, 97))
    v = np.nan_to_num(np.clip((hi - d) / (hi - lo), 0, 1))
    return (plt.get_cmap("viridis")(v)[..., :3] * 255).astype(np.uint8)


def cloud(ax, x, y, w, size=3.2):
    """Oblique view of the sampled points; blue = object, grey = surroundings."""
    p, own = pts[0, :, :3], pts[0, :, 3] > .5
    u, v = p[:, 0] * .94 + p[:, 1] * .34, -p[:, 0] * .2 + p[:, 1] * .55 + p[:, 2] * .9
    k = w / 2 / max(np.abs(u).max(), 1e-6)
    u, v, o = x + w / 2 + u * k, y + (v - v.min()) * k, np.argsort(-p[:, 1])
    ax.scatter(u[o], v[o], s=size, c=np.where(own[o], "#3b73b9", "#bdc1c6"), lw=0, zorder=4)
    return (v.max() - y)


def patch_picture(i):
    h, own, other = patch[i].numpy()
    v = np.clip((h + 1.) / 2.6, 0, 1)[..., None]
    c = v * np.where(own[..., None] > .5, np.array([.36, .62, .95]), np.where(other[..., None] > .5, np.array([.98, .68, .38]), np.array([.72, .72, .72]))) + .12
    return np.kron(np.uint8(255 * np.clip(c, 0, 1)).transpose(1, 0, 2), np.ones((6, 6, 1), np.uint8))


def camera_picture():
    im = rgb.copy()
    im = cv2.resize(im, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    return im


def scores(ax, x, y, w, v, h=1.5, gap=.75, c=ORANGE):
    """Bars, best on top."""
    for i, a in enumerate(v):
        yy = y - i * (h + gap)
        ax.add_patch(Rectangle((x, yy), w, h, fc="#f1f3f4", ec="none", zorder=3)), ax.add_patch(Rectangle((x, yy), max(w * a, .15), h, fc=c[1], ec="none", zorder=4))
        text(ax, x + w + .5, yy + h / 2, f"{a:.2f}", 6.6, ha="left")


def group(ax, x, y, w, h, t, c):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4", fc=c[0], ec=c[1], lw=1, ls=(0, (4, 2)), alpha=.32, zorder=0))
    text(ax, x + 1.2, y + h - 1.9, t, 8.6, c[1], ha="left", weight="bold", zorder=4)


# ------------------------------------------------------------------ figure 1: learning loop
def overview():
    f, ax = canvas(160, 76)
    ax._lim = ((0, 160), (0, 76))
    group(ax, 27, 38, 88, 37, "Policy", BLUE)
    group(ax, 118, 38, 41, 37, "Environment", GREEN)
    group(ax, 27, 1, 132, 34, "Learning", ORANGE)
    picture(ax, depth_picture()[AREA], 1, 44, 22)
    text(ax, 12, 41.2, "State  $s$", 9)
    arrow(ax, (23, 55), (30, 55))
    trapezoid(ax, 30, 46, 13, 18, "Proposal\nnetwork", BLUE, .6, 8.4)
    arrow(ax, (43, 55), (47, 55))
    picture(ax, crop(steps[-1], np.full(48, .5)), 47, 46, 18)
    text(ax, 56, 41.8, "Candidate actions", 8.2)
    arrow(ax, (65, 55), (69, 55))
    trapezoid(ax, 69, 46, 13, 18, "Value\nnetwork\n$Q(s,a)$", ORANGE, .6, 8.4)
    arrow(ax, (82, 55), (86, 55))
    picture(ax, crop(steps[-1], q), 86, 46, 18)
    text(ax, 95, 41.8, "Values, dark = high", 8.2)
    arrow(ax, (104, 55), (124, 55))
    text(ax, 111, 57, "action  $a$", 8.2, zorder=6), text(ax, 95, 66.4, "half by value, half at random", 7.4, SUB)
    picture(ax, crop(steps[-1], q, 1, soft=1.), 124, 44, 25)
    text(ax, 136.5, 41, "Simulated pick of $a$", 8.2)
    arrow(ax, (12, 66), (12, 69.4), (75.5, 69.4), (75.5, 62.6))
    # reward and buffer
    arrow(ax, (149, 50), (153.4, 50), (153.4, 19), (146, 19))
    for y, c, t, u in ((20.6, GREEN, "$r = 1$", "carried away"), (9.8, ("#f8cecc", "#b85450"), "$r = 0$", "lost or missed")):
        block(ax, 126, y, 20, 7.6, t, c, 9, u)
    text(ax, 136, 5.6, "Reward", 8.4)
    arrow(ax, (126, 19), (117.5, 19))
    for k in (4, 3, 2, 1, 0):
        ax.add_patch(FancyBboxPatch((86 + k * 1.5, 9.6 + k * 1.5), 25, 12, boxstyle="round,pad=0,rounding_size=.7", fc="white", ec=LINE, lw=.9, zorder=3 + (4 - k) * .2))
    picture(ax, patch_picture(order[0]), 87.6, 10.8, 4.8, z=4.4), text(ax, 101.6, 17.4, "$(s,\\ a,\\ r)$", 10.5, zorder=5), text(ax, 101.6, 13, "one entry per pick", 6.8, SUB, zorder=5)
    text(ax, 101.5, 5.6, "Replay buffer", 8.4)
    arrow(ax, (86, 16), (68, 16))
    block(ax, 48, 9, 20, 14, "Fit Q to rewards", ORANGE, 8.6, "cross-entropy")
    arrow(ax, (58, 23), (58, 36.4), (75.5, 36.4), (75.5, 47.4), dash=True, c=ORANGE[1], lw=1.4)
    text(ax, 66.5, 30.6, "update, 5 rounds", 8, ORANGE[1])
    f.savefig("figures/fig1_learning_loop.png"), plt.close(f)


# ------------------------------------------------------------------ figure 2: layers
def layers():
    f, ax = canvas(160, 104)
    ax._lim = ((0, 160), (0, 104))
    group(ax, 1, 45, 113, 58, "(a)  Proposal network" if RL else "(a)  Generator", BLUE)
    group(ax, 117, 45, 42, 58, "(b)  Decoder block", GREEN)
    group(ax, 1, 1, 158, 41, "(c)  Value network  Q(s, a)" if RL else "(c)  Discriminator", ORANGE)
    # object branch
    cloud(ax, 4, 82, 15)
    text(ax, 11.5, 78.6, "Object points\n384 × 4", 7.2, SUB)
    arrow(ax, (20, 88), (25, 88))
    block(ax, 25, 81, 13, 14, "Group", GREY, 8.4, "48 × 16 × 8")
    arrow(ax, (38, 88), (42, 88))
    block(ax, 42, 81, 13, 14, "Shared MLP", BLUE, 8.4, "+ max pool")
    arrow(ax, (55, 88), (59, 88))
    tokens(ax, 59, 80.6, 6, BLUE)
    arrow(ax, (61.6, 88), (66, 88))
    for k in (2, 1, 0):
        block(ax, 66 + k * 1.1, 81 + k * 1.1, 21, 13, "Self-attention" if k == 0 else "", BLUE, 8.4, "+ MLP, 4 heads" if k == 0 else "")
    text(ax, 91.8, 95.6, "× 3", 9, BLUE[1], weight="bold")
    arrow(ax, (89.4, 88), (96, 88))
    tokens(ax, 96, 80.6, 6, BLUE)
    text(ax, 101.6, 88, "48 × 160", 7.2, SUB, rotation=90)
    # grasp branch
    picture(ax, crop(steps[0], np.full(48, .55)), 4, 55, 15)
    text(ax, 11.5, 51.6, "Noisy grasps\n48 × 8", 7.2, SUB)
    arrow(ax, (19, 62.5), (25, 62.5))
    block(ax, 25, 56, 11, 13, "MLP", GREEN, 8.4)
    arrow(ax, (36, 62.5), (41, 62.5))
    tokens(ax, 41, 55, 6, GREEN)
    text(ax, 46.2, 62.5, "48 × 160", 7.2, SUB, rotation=90)
    arrow(ax, (48.6, 62.5), (54, 62.5))
    for k in (2, 1, 0):
        block(ax, 54 + k * 1.1, 56 + k * 1.1, 21, 13, "Decoder block" if k == 0 else "", GREEN, 8.4, "see (b)" if k == 0 else "")
    text(ax, 79.8, 70.8, "× 5", 9, GREEN[1], weight="bold")
    arrow(ax, (97, 80), (97, 75), (64, 75), (64, 71.2))
    text(ax, 81, 76.6, "keys, values", 7.2, SUB)
    arrow(ax, (77.4, 62.5), (82, 62.5))
    block(ax, 82, 56, 10, 13, "Linear", GREEN, 8.4)
    arrow(ax, (92, 62.5), (96, 62.5))
    picture(ax, crop(steps[-1], np.full(48, .55)), 96, 55, 15)
    text(ax, 103.5, 51.6, "Clean grasps\n48 × 8", 7.2, SUB)
    block(ax, 41, 47.2, 16, 5, "sin/cos + MLP", PURPLE, 7.4)
    text(ax, 34, 49.7, "Noise level  $t$", 7.6)
    arrow(ax, (39, 49.7), (41, 49.7))
    arrow(ax, (57, 49.7), (64.5, 49.7), (64.5, 56))
    # decoder block
    X, W = 129, 20
    c = X + W / 2
    arrow(ax, (c, 47.5), (c, 52))
    for y, a, b, col in ((52, "Layer norm", "", GREY), (59.4, "Cross-attention", "4 heads", BLUE), (74, "Layer norm", "", GREY), (81.4, "MLP", "160 – 480 – 160", GREEN)):
        block(ax, X, y, W, 7 if b else 4.6, a, col, 8, b)
    arrow(ax, (c, 56.6), (c, 59.4)), arrow(ax, (c, 78.6), (c, 81.4))
    for y0_, y1_ in ((49.6, 69.4), (71.8, 91.4)):
        arrow(ax, (c, y0_), (X + W + 5, y0_), (X + W + 5, y1_), (c + 1.5, y1_))
        ax.add_patch(Circle((c, y1_), 1.5, fc="white", ec=LINE, lw=1.1, zorder=6)), text(ax, c, y1_, "+", 9, zorder=7)
    arrow(ax, (c, 66.4), (c, 67.9)), arrow(ax, (c, 70.9), (c, 74)), arrow(ax, (c, 88.4), (c, 89.9)), arrow(ax, (c, 92.9), (c, 97.6))
    ax.plot([121.6, 121.6], [50.6, 76.3], color=PURPLE[1], lw=1.1, zorder=5)
    text(ax, 121.6, 48.8, "$t$", 9.5)
    arrow(ax, (121.6, 54.3), (X, 54.3), c=PURPLE[1]), arrow(ax, (121.6, 76.3), (X, 76.3), c=PURPLE[1])
    text(ax, 125.2, 78.6, "scale,\nshift", 6.8, PURPLE[1])
    arrow(ax, (125, 62.9), (X, 62.9), c=BLUE[1]), text(ax, 124.8, 65.4, "K, V", 6.8, BLUE[1])
    # value network
    for k in (2, 1, 0):
        picture(ax, patch_picture(order[k * 6]), 4 + k * 1.3, 22 + k * 1.3, 10.5, z=3 + (2 - k) * .3)
    text(ax, 10.6, 13.2, "Height patches\n3 × 32 × 16", 7.2, SUB)
    arrow(ax, (18.4, 26.5), (23.5, 26.5))
    x_, conv = 23.5, [v for v in dis.modules() if isinstance(v, torch.nn.Conv2d)]
    size = np.array(m.PATCH, float)
    for v in conv:
        size = size / v.stride[0]
        w, h = v.out_channels / 24, size[0] * .52
        e = volume(ax, x_, 26.5 - h / 2, w, h, size[1] * .52, ORANGE)
        text(ax, x_ + w / 2, 13.9, str(v.out_channels), 7.6), text(ax, x_ + w / 2, 11.4, f"{size[0]:.0f} × {size[1]:.0f}", 6.6, SUB)
        arrow(ax, (e + .3, 26.5), (e + 6, 26.5))
        x_ = e + 6
    text(ax, 62, 6.4, "3 × 3 convolutions with batch normalisation and ReLU  (channels, map size)", 7.2, SUB)
    lin = [v for v in dis.modules() if isinstance(v, torch.nn.Linear)]
    n_ = [lin[0].in_features] + [v.out_features for v in lin]
    y0_ = tokens(ax, x_, 19.6, 6, ORANGE, 1.8)
    text(ax, x_ + .9, 13.9, str(n_[0] - 5), 7.6), text(ax, x_ + .9, 11.4, "features", 6.6, SUB)
    p_ = x_ + 12
    arrow(ax, (x_ + 2.4, 26.5), (p_ - 1.5, 26.5))
    ax.add_patch(Circle((p_, 26.5), 1.5, fc="white", ec=LINE, lw=1.1, zorder=6)), text(ax, p_, 26.5, "C", 7.4, zorder=7)
    block(ax, p_ - 5.5, 6, 11, 6.4, "Pose", PURPLE, 8, "5 values"), arrow(ax, (p_, 12.4), (p_, 25))
    arrow(ax, (p_ + 1.5, 26.5), (p_ + 6, 26.5))
    x_ = p_ + 6
    for a, h in zip(n_[1:-1], (20, 14)):
        block(ax, x_, 26.5 - h / 2, 5, h, f"Linear  {a}", ORANGE, 7.6, rot=90)
        arrow(ax, (x_ + 5, 26.5), (x_ + 9.6, 26.5))
        x_ += 9.6
    ax.add_patch(Circle((x_ + 2.1, 26.5), 2.1, fc=ORANGE[0], ec=ORANGE[1], lw=1.1, zorder=3)), text(ax, x_ + 2.1, 26.5, "σ", 9, zorder=4)
    arrow(ax, (x_ + 4.2, 26.5), (x_ + 8, 26.5))
    text(ax, x_ + 12.6, 26.5, "$Q(s,a)$" if RL else "Score", 10, weight="bold"), text(ax, x_ + 12.6, 22.9, "0 – 1", 7.2, SUB)
    print("layers end at", x_ + 16, "conv", [v.out_channels for v in conv], "linear", n_)
    f.savefig("figures/fig2_networks.png"), plt.close(f)


overview()
layers()
