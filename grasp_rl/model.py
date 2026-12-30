"""Actions and action values: a proposal network suggests grasps for every item, a second network gives the value Q(s, a) of each one.

Q was learned from the outcome of simulated picks (reward 1 = carried away), so it estimates the probability of success. Its input is
the height map in the frame of the gripper and the pose.

pose (7): x, y, z of the TCP [m], yaw (mod 180 deg, the jaws are symmetric), lean x, lean y [rad], width [m]
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_ITEM, N_NEAR, N_CENTRE, KNN = 256, 128, 48, 16                    # points: of the item, around it; tokens; points per token
STEPS, SAMPLES, SAMPLE_STEPS = 100, 48, 8                           # noise steps in training; grasps per item; steps when used
PATCH = (32, 16)                                                    # cells along the opening / across
PATCH_SIZE = (.160, .080)                                           # m
NEAR = .07                                                          # m around the item that count as neighbourhood


def encode(pose, centre):
    """pose (..., 7), centre x, y of the item (..., 2) -> 8 numbers of about unit size."""
    a = 2 * pose[..., 3]
    return torch.stack([(pose[..., 0] - centre[..., 0]) / .04, (pose[..., 1] - centre[..., 1]) / .04, pose[..., 2] / .03 - 1.3,
                        torch.cos(a) * 1.4, torch.sin(a) * 1.4, pose[..., 4] / .25, pose[..., 5] / .25, (pose[..., 6] - .06) / .03], -1)


def decode(g, centre, max_lean=45.):
    """8 numbers -> pose (..., 7); max_lean: deg from the vertical."""
    lean = g[..., 5:7] * .25
    n = lean.norm(dim=-1, keepdim=True)
    lean = lean * (n.clamp(max=round(float(np.radians(max_lean)), 4)) / n.clamp(min=1e-6))
    return torch.cat([g[..., :2] * .04 + centre, (g[..., 2:3] + 1.3) * .03, (torch.atan2(g[..., 4], g[..., 3]) / 2)[..., None],
                      lean, (g[..., 7:8] * .03 + .06).clamp(.003, .15)], -1)


def alpha_bar(t):
    """Cosine schedule, t in 0 .. 1."""
    return torch.cos((t + .008) / 1.008 * np.pi / 2).clamp(1e-3) ** 2


class Block(nn.Module):
    """Grasp tokens look at the item; the noise time t shifts and scales the features."""

    def __init__(self, d, heads=4):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d, elementwise_affine=False), nn.LayerNorm(d, elementwise_affine=False)
        self.att = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 3 * d), nn.GELU(), nn.Linear(3 * d, d))
        self.mod = nn.Linear(d, 6 * d)
        nn.init.zeros_(self.mod.weight), nn.init.zeros_(self.mod.bias)

    def forward(self, x, mem, t):
        s1, k1, g1, s2, k2, g2 = self.mod(t).chunk(6, -1)
        y = self.n1(x) * (1 + k1) + s1
        x = x + (1 + g1) * self.att(y, mem, mem, need_weights=False)[0]
        return x + (1 + g2) * self.mlp(self.n2(x) * (1 + k2) + s2)

    def memory(self, mem):
        """Keys and values of the tokens; they stay the same in all denoising steps."""
        d, w, b = mem.shape[-1], self.att.in_proj_weight, self.att.in_proj_bias
        k, v = F.linear(mem, w[d:], b[d:]).chunk(2, -1)
        return [a.unflatten(-1, (self.att.num_heads, -1)).transpose(1, 2) for a in (k, v)]

    def step(self, x, memory, mod):
        """Same as forward, with the results of `memory` and of `mod`."""
        s1, k1, g1, s2, k2, g2 = mod
        d, w, b = x.shape[-1], self.att.in_proj_weight, self.att.in_proj_bias
        q = F.linear(self.n1(x) * (1 + k1) + s1, w[:d], b[:d]).unflatten(-1, (self.att.num_heads, -1)).transpose(1, 2)
        x = x + (1 + g1) * self.att.out_proj(F.scaled_dot_product_attention(q, *memory).transpose(1, 2).flatten(2))
        return x + (1 + g2) * self.mlp(self.n2(x) * (1 + k2) + s2)


class Generator(nn.Module):
    """holes: a fifth number per point tells whether the camera measured it (0) or its height is only a guess (1)."""

    def __init__(self, d=160, enc=3, dec=5, holes=False):
        super().__init__()
        self.holes = holes
        self.group = nn.Sequential(nn.Linear(8 + 2 * holes, 64), nn.GELU(), nn.Linear(64, d), nn.GELU(), nn.Linear(d, d))
        self.place = nn.Sequential(nn.Linear(4 + holes, d), nn.GELU(), nn.Linear(d, d))
        self.enc = nn.ModuleList(nn.TransformerEncoderLayer(d, 4, 3 * d, 0., "gelu", batch_first=True, norm_first=True) for _ in range(enc))
        self.inp = nn.Sequential(nn.Linear(8, d), nn.GELU(), nn.Linear(d, d))
        self.time = nn.Sequential(nn.Linear(32, d), nn.GELU(), nn.Linear(d, d))
        self.dec = nn.ModuleList(Block(d) for _ in range(dec))
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 8))

    def tokens(self, pts):
        """pts (B, N_ITEM + N_NEAR, 4): x, y from the item centre, z [0.1 m], 1 = belongs to the item; random order within both parts.
        A fifth column, 1 = height not measured, is used by a network with holes and ignored by others."""
        if self.holes and pts.shape[-1] == 4:
            pts = F.pad(pts, (0, 1))
        pts = pts[..., :4 + self.holes]
        k = N_CENTRE * 3 // 4
        c = torch.cat([pts[:, :k], pts[:, N_ITEM:N_ITEM + N_CENTRE - k]], 1)
        near = torch.cdist(c[..., :3], pts[..., :3]).topk(KNN, largest=False)[1]
        q = torch.gather(pts[:, None].expand(-1, c.shape[1], -1, -1), 2, near[..., None].expand(-1, -1, -1, pts.shape[-1]))
        around = c[:, :, None].expand(-1, -1, KNN, -1)
        rel = torch.cat([(q[..., :3] - c[:, :, None, :3]) * 4, q[..., 3:4], around[..., :4], q[..., 4:], around[..., 4:]], -1)
        x = self.group(rel).amax(2) + self.place(c)
        for e in self.enc:
            x = e(x)
        return x

    def level(self, t):
        """Features of the noise level, (B, 1, d)."""
        e = t[:, None] * (torch.exp(torch.arange(16, device=t.device) * -.5) * 1000)
        return self.time(torch.cat([torch.sin(e), torch.cos(e)], -1))[:, None]

    def forward(self, g, t, mem):
        """Noisy grasps g (B, n, 8) at the times t (B,) in 0 .. 1 -> the clean grasps."""
        h = self.level(t)
        x = self.inp(g)
        for b in self.dec:
            x = b(x, mem, h)
        return self.out(x)

    @torch.no_grad()
    def sample(self, pts, n=SAMPLES, steps=SAMPLE_STEPS, rng=None):
        mem = self.tokens(pts)
        memory = [b.memory(mem) for b in self.dec]
        g = torch.randn(len(pts), n, 8, device=pts.device, generator=rng)
        ts = torch.linspace(1, 0, steps + 1, device=pts.device)
        for a, b in zip(ts[:-1], ts[1:]):
            h, x = self.level(a[None]), self.inp(g)
            for block, m in zip(self.dec, memory):
                x = block.step(x, m, block.mod(h).chunk(6, -1))
            x0 = self.out(x).clamp(-6, 6)
            A, B = alpha_bar(a), alpha_bar(b)
            eps = (g - A.sqrt() * x0) / (1 - A).sqrt()
            g = B.sqrt() * x0 + (1 - B).sqrt() * eps if b > 0 else x0
        return g


def generator_of(weights, holes=False):
    """The generator these weights belong to. holes: it also learns which points were not measured; without training that changes nothing."""
    if holes and weights["place.0.weight"].shape[1] == 4:
        weights = {**weights, "group.0.weight": F.pad(weights["group.0.weight"], (0, 2)), "place.0.weight": F.pad(weights["place.0.weight"], (0, 1))}
    net = Generator(holes=weights["place.0.weight"].shape[1] == 5)
    net.load_state_dict(weights)
    return net


class Discriminator(nn.Module):
    """Action value Q(s, a) of a grasp from what is between and beside the open jaws.
    holes: a further map shows where the camera measured nothing, for example on clear plastic; the height is only a guess there."""

    def __init__(self, holes=False):
        super().__init__()
        self.holes = holes
        c = lambda i, o, s: nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))
        self.net = nn.Sequential(c(3 + holes, 32, 1), c(32, 48, 2), c(48, 48, 1), c(48, 96, 2), c(96, 96, 1), c(96, 128, 2), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(128 * PATCH[0] * PATCH[1] // 64 + 5, 192), nn.ReLU(True), nn.Dropout(.1), nn.Linear(192, 96), nn.ReLU(True), nn.Linear(96, 1))

    def forward(self, patch, extra):
        x = patch[:, :3]
        if self.holes:
            x = torch.cat([x, patch[:, 3:] if patch.shape[1] > 3 else torch.zeros_like(patch[:, :1])], 1)
        return self.head(torch.cat([self.net(x), extra], 1))[:, 0]


def value_of(weights, holes=False):
    """The value network these weights belong to. holes: it also gets the map of the holes; without training it changes nothing."""
    w = weights["net.0.0.weight"]
    if holes and w.shape[1] == 3:
        weights = {**weights, "net.0.0.weight": torch.cat([w, torch.zeros_like(w[:, :1])], 1)}
    net = Discriminator(weights["net.0.0.weight"].shape[1] == 4)
    net.load_state_dict(weights)
    return net


def patches(H, L, scene, item, pose, x0, y0, cell, hole=None):
    """Height map around each grasp in the frame of the gripper. H (S, rows, cols) [m], L item ids, scene / item (n,), pose (n, 7);
    hole (S, rows, cols): cells without depth, gives a fourth map."""
    dev = pose.device
    u = (torch.arange(PATCH[0], device=dev) + .5) / PATCH[0] * PATCH_SIZE[0] - PATCH_SIZE[0] / 2
    v = (torch.arange(PATCH[1], device=dev) + .5) / PATCH[1] * PATCH_SIZE[1] - PATCH_SIZE[1] / 2
    c, s = torch.cos(pose[:, 3])[:, None, None], torch.sin(pose[:, 3])[:, None, None]
    gx = pose[:, 0, None, None] + c * u[None, :, None] - s * v[None, None]
    gy = pose[:, 1, None, None] + s * u[None, :, None] + c * v[None, None]
    i, j = ((gx - x0) / cell).floor().long(), ((gy - y0) / cell).floor().long()
    inside = (i >= 0) & (j >= 0) & (i < H.shape[2]) & (j < H.shape[1])
    at = scene[:, None, None], j.clamp(0, H.shape[1] - 1), i.clamp(0, H.shape[2] - 1)
    h, l = torch.where(inside, H[at], .3), torch.where(inside, L[at], -1)
    lean = pose[:, 4:6]                                             # in the frame of the jaws
    lu, lv = lean[:, 0] * c[:, 0, 0] + lean[:, 1] * s[:, 0, 0], -lean[:, 0] * s[:, 0, 0] + lean[:, 1] * c[:, 0, 0]
    rel = h - pose[:, 2, None, None] + (torch.tan(lu)[:, None, None] * u[None, :, None] + torch.tan(lv)[:, None, None] * v[None, None])
    x = torch.stack([rel.clamp(-.1, .15) * 15, (l == item[:, None, None]).float(), ((l >= 0) & (l != item[:, None, None])).float()]
                    + ([] if hole is None else [(inside & hole[at]).float()]), 1)
    return x, torch.stack([pose[:, 2] / .03 - 1.3, lu * 3, lv * 3, lean.norm(dim=1) * 3, (pose[:, 6] - .06) / .03], 1)


def item_points(H, L, x0, y0, cell, rng, n_item=N_ITEM, n_near=N_NEAR, ids=None, least=12, hole=None):
    """Points of every item and of its neighbourhood. Returns ids, centres (n, 2), points (n, n_item + n_near, 4) in 0.1 m;
    with hole (cells without depth) a fifth column."""
    out, cen, keep = [], [], []
    for o in (np.unique(L[L >= 0]) if ids is None else ids):
        j, i = np.nonzero(L == o)
        if len(j) < least:
            continue
        a, b = max(j.min() - int(NEAR / cell), 0), max(i.min() - int(NEAR / cell), 0)
        w = np.s_[a:j.max() + int(NEAR / cell) + 1, b:i.max() + int(NEAR / cell) + 1]
        jj, ii = np.nonzero(L[w] != o)
        jj, ii = jj + a, ii + b
        k, m = rng.choice(len(j), n_item, len(j) < n_item), rng.choice(len(jj), n_near, len(jj) < n_near)
        j_, i_ = np.r_[j[k], jj[m]], np.r_[i[k], ii[m]]
        c = np.array([x0 + (i.mean() + .5) * cell, y0 + (j.mean() + .5) * cell])
        out.append(np.c_[(x0 + (i_ + .5) * cell - c[0]) * 10, (y0 + (j_ + .5) * cell - c[1]) * 10, H[j_, i_] * 10, np.arange(n_item + n_near) < n_item, *([] if hole is None else [hole[j_, i_]])])
        cen.append(c), keep.append(o)
    n = n_item + n_near
    return np.array(keep, int), np.array(cen, np.float32).reshape(-1, 2), np.array(out, np.float32).reshape(-1, n, 4 if hole is None else 5)


class PolicyNetworks:
    """Both networks together: grasps with scores for all items of one height map."""

    def __init__(self, path, use_gpu=False):
        self.dev = "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
        d = torch.load(path, map_location="cpu", weights_only=True)
        self.gen, self.dis = generator_of(d["generator"]), value_of(d["discriminator"])
        self.max_lean = float(d.get("max_lean", 30.))               # deg, older weights know nothing beyond 30
        self.tolerant = d.get("version", 1) >= 2                    # its score includes position errors already
        self.gen.to(self.dev).eval(), self.dis.to(self.dev).eval()

    @torch.no_grad()
    def judge(self, H, L, x0, y0, cell, pose, item, hole=None):
        """Score of any grasps, whoever proposed them: one scale for all methods. hole: cells without depth."""
        if not len(pose):
            return np.zeros(0)
        t = lambda a, d: torch.tensor(np.asarray(a), dtype=d, device=self.dev)
        item = t(item, torch.long)
        hole = None if hole is None else t(hole, torch.bool)[None]
        x, e = patches(t(H, torch.float32)[None], t(L, torch.long)[None], torch.zeros_like(item), item, t(pose, torch.float32), x0, y0, cell, hole)
        return torch.sigmoid(self.dis(x, e)).cpu().numpy().astype(float)

    @torch.no_grad()
    def __call__(self, H, L, x0, y0, cell, ids, samples=SAMPLES, hole=None):
        """Poses (n, 7), scores, item ids; `samples` grasps per item, each one is generated independently. hole: cells without depth."""
        ids, cen, pts = item_points(H, L, x0, y0, cell, np.random.default_rng(0), ids=ids, hole=hole)
        if not len(ids):
            return np.zeros((0, 7)), np.zeros(0), np.zeros(0, int)
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(self.dev)
        g = self.gen.sample(t(pts), samples, rng=torch.Generator(self.dev).manual_seed(0))
        pose = decode(g, t(cen)[:, None], self.max_lean).reshape(-1, 7)
        item = t(ids).repeat_interleave(samples)
        hole = None if hole is None else t(hole)[None]
        x, e = patches(t(H.astype(np.float32))[None], t(L.astype(np.int64))[None], torch.zeros_like(item), item, pose, x0, y0, cell, hole)
        return pose.cpu().numpy().astype(float), torch.sigmoid(self.dis(x, e)).cpu().numpy().astype(float), item.cpu().numpy()
