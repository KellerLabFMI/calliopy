"""Train the network of calliopy.rois._cell_net with ROIs that people have drawn at many sites; quick with a graphics card.

    python tools/cell_training.py FOLDER... --out NET.npz [--groups GROUPS.json --without a b c]

needs torch. FOLDER is as in ``tools/cell_model.py``; the first recording of each site is used. GROUPS.json says which group (project) a
site belongs to, ``{"1": "a", ...}``; the sites of the groups after ``--without`` are left out, so the network can be tested with them.
Groups are seen in proportion to the square root of their number of sites.

What people have drawn is not simply the truth, so the parts of an image count differently:

- The network learns the convex hull of a ROI. ROIs that fill less than 65 % of it are fragments: they are neither cells nor background.
- Dim cells are rarely drawn, and a network that is right on average leaves them out. So cells that are dim in the mean image count three times,
  those that are dim but stand out in the activity map four times, and dim ones with a dark nucleus inside a closed rim six times.
- A place where nothing was drawn, but where the present network sees a cell in one of the two images, counts less as background.
- The activity map is sometimes replaced by the mean image, and the mean image sometimes made faint, so the network has to use both.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import torch
from cell_model import corners, read, sites
from matplotlib.path import Path as Polygon
from torch import nn
from torch.nn import functional as fn

from calliopy.rois import _cell_net, _cells
from calliopy.rois._cell_net import CELL, RAYS

WIDTHS = (24, 32, 48, 64)
"""Channels of the network at each level."""
CROP, SIDES, PATCH = 192, 32, 32
WHOLE = 0.65
"""A ROI that fills less of its convex hull is a fragment."""
DIM, ACTIVE, CLOSED = 1.03, 1.22, 0.7
"""Rim against surround in the normalised mean image; cell against surround in the activity map; part of the way round with a rim."""
WEIGHT_DIM, WEIGHT_ACTIVE, WEIGHT_NUCLEUS, UNDRAWN = 3.0, 4.0, 6.0, 0.1
SAME, FAINT = 0.12, 0.1
"""How often the activity map is the mean image, and how often the mean image is faint."""


def around(corner: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Middle of a convex cell, and the distance of its edge in ``count`` directions."""
    y, x = corner.T
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    middle = np.array([((y + np.roll(y, -1)) * cross).sum(), ((x + np.roll(x, -1)) * cross).sum()]) / (3 * cross.sum())
    side = np.roll(corner, -1, 0) - corner
    out = np.column_stack([side[:, 1], -side[:, 0]]) / (np.hypot(*side.T)[:, None] + 1e-9)
    height = ((corner - middle) * out).sum(1)
    out *= np.where(height < 0, -1, 1)[:, None]
    angle = np.arange(count) * 2 * np.pi / count
    towards = out @ np.stack([np.sin(angle), np.cos(angle)])
    return middle, np.where(towards > 1e-6, np.abs(height)[:, None] / np.where(towards > 1e-6, towards, 1), 1e9).min(0)


def closed_rim(image: np.ndarray, middle: np.ndarray, edge: np.ndarray) -> np.ndarray:
    """Per cell the part of the way round where a rim is brighter than the middle and than the surround."""
    im = ndi.gaussian_filter(image, 0.8)
    angle = np.arange(edge.shape[1]) * 2 * np.pi / edge.shape[1]

    def at(part):
        r = edge[..., None] * np.asarray(part)
        return ndi.map_coordinates(im, [middle[:, 0, None, None] + np.sin(angle)[None, :, None] * r,
                                        middle[:, 1, None, None] + np.cos(angle)[None, :, None] * r], order=1, mode="nearest")

    inside = at([0, 0.15, 0.3]).mean((1, 2))[:, None] + 0.15
    outside = np.median(at([1.3, 1.45, 1.6]).reshape(len(middle), -1), 1)[:, None] + 0.15
    rim = at(np.arange(0.5, 1.06, 0.11)).max(2)
    return ((rim > inside) & (rim > outside)).mean(1)


def filled(corner: np.ndarray, low: np.ndarray, high: np.ndarray, shape: tuple[int, ...]) -> tuple[tuple[slice, slice], np.ndarray]:
    """A window of an image, and which of its pixels are in the cell."""
    low, high = np.maximum(np.floor(low).astype(int), 0), np.minimum(np.ceil(high).astype(int) + 1, shape)
    here = np.s_[low[0] : max(high[0], low[0]), low[1] : max(high[1], low[1])]
    row, column = np.mgrid[here]
    return here, Polygon(corner).contains_points(np.column_stack([row.ravel(), column.ravel()])).reshape(row.shape)


def contrast(images: np.ndarray, corner: np.ndarray, cells: np.ndarray) -> tuple[float, float]:
    """Rim against surround in the mean image, whole cell against surround in the activity map. ``cells``: where any cell is."""
    middle, edge = around(corner, SIDES)
    size = 2 * np.sqrt((edge**2).mean())
    here, inside = filled(corner, middle - 1.6 * size - 2, middle + 1.6 * size + 2, cells.shape)
    if inside.sum() < 8 or inside.all():
        return np.nan, np.nan
    depth, away = ndi.distance_transform_edt(inside), ndi.distance_transform_edt(~inside)
    near = (away > 0.12 * size) & (away < 0.45 * size)
    surround = near & ~cells[here]
    if surround.sum() < 10:
        surround = near
    rim = inside & (depth < 0.6 * depth.max())
    if not surround.any() or not rim.any():
        return np.nan, np.nan
    mean, act = images[0][here], images[1][here]
    return mean[rim].mean() - mean[surround].mean(), act[inside].mean() - act[surround].mean()


def training_layer(template: np.ndarray, act: np.ndarray, drawn: list[np.ndarray]) -> dict | None:
    """Images, cells and how much each cell counts; None for a layer with few ROIs, or with ROIs that are not whole cells."""
    pixel = _cells.pixel_shape(template.shape)
    images, scale = _cells._network_images(template, act, None, pixel)
    drawn = [p for p in drawn if len(p) > 3]
    if not 10 <= len(drawn) <= 300 or images.shape[1:] != (_cells._ROWS, _cells._ROWS):
        return None
    hulls = [(corners(p, pixel) + 0.5) * scale - 0.5 for p in drawn]
    stars = [around(h, SIDES) for h in hulls]
    middle, edge = np.array([m for m, _ in stars]), np.array([e for _, e in stars])
    area = 0.5 * np.sin(2 * np.pi / SIDES) * (edge * np.roll(edge, 1, 1)).sum(1)
    whole = np.array([len(p) for p in drawn]) * pixel * scale**2 / area >= WHOLE
    if whole.sum() < 10 or whole.mean() < 0.5 or not 7.5 < 2 * np.sqrt(np.median(area) / np.pi) < 24:
        return None
    cells = np.zeros(images.shape[1:], bool)
    for h in hulls:
        here, inside = filled(h, h.min(0), h.max(0), cells.shape)
        cells[here] |= inside
    rim, active = np.array([contrast(images, h, cells) for h in hulls]).T
    closed, dim = closed_rim(images[0], middle, edge[:, ::2]), rim <= DIM
    weight = np.where(dim, WEIGHT_DIM, 1.0)
    weight[dim & (active >= ACTIVE)] = WEIGHT_ACTIVE
    weight[dim & (closed >= 0.55)] = np.maximum(weight[dim & (closed >= 0.55)], (1 + WEIGHT_NUCLEUS) / 2)
    weight[dim & (closed >= CLOSED)] = WEIGHT_NUCLEUS
    angle = np.arange(SIDES) * 2 * np.pi / SIDES
    outline = middle[:, None] + edge[..., None] * np.stack([np.sin(angle), np.cos(angle)], -1)
    return {"images": np.round((images + 4) * 25).astype(np.uint8), "cells": outline.astype(np.float32), "weight": np.where(whole, weight, 0)}


class Net(nn.Module):
    """The network of :mod:`calliopy.rois._cell_net`."""

    def __init__(self, widths) -> None:
        super().__init__()

        def two(a, b):
            parts = [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU()]
            return nn.Sequential(*parts, nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU())

        self.down = nn.ModuleList(two(a, b) for a, b in itertools.pairwise((8, *widths)))
        self.up = nn.ModuleList(two(a + b, a) for a, b in reversed(list(itertools.pairwise(widths))))
        self.last = nn.Conv2d(widths[0], 1 + RAYS, 1)
        nn.init.zeros_(self.last.weight)
        with torch.no_grad():
            self.last.bias[0], self.last.bias[1:] = -3, float(np.log(CELL / 2))

    def forward(self, x):
        x, levels = fn.pixel_unshuffle(x, 2), []
        for k, block in enumerate(self.down):
            x = block(fn.max_pool2d(x, 2) if k else x)
            levels.append(x)
        for block, other in zip(self.up, levels[-2::-1], strict=True):
            x = block(torch.cat([fn.interpolate(x, scale_factor=2, mode="nearest"), other], 1))
        return self.last(x)

    def weights(self) -> dict[str, np.ndarray]:
        """For :func:`calliopy.rois._cell_net.network`: each convolution and the normalisation after it become one convolution."""
        parts = [m for block in (*self.down, *self.up) for m in block if not isinstance(m, nn.ReLU)]
        out = {}
        for n, (c, b) in enumerate(itertools.batched(parts, 2)):
            gain = b.weight / torch.sqrt(b.running_var + b.eps)
            out[f"w{n}"], out[f"b{n}"] = c.weight * gain[:, None, None, None], b.bias - b.running_mean * gain
        out[f"w{n + 1}"], out[f"b{n + 1}"] = self.last.weight, self.last.bias
        return {k: v.detach().cpu().numpy() for k, v in out.items()}


def seen(images: torch.Tensor, weights: dict[str, torch.Tensor]) -> torch.Tensor:
    """Likelihood of a cell by a network that is given as arrays, for ``[layers x 2 x rows x columns]``."""
    n, levels = 0, []

    def two(x):
        nonlocal n
        for _ in range(2):
            x = fn.relu(fn.conv2d(x, weights[f"w{n}"], weights[f"b{n}"], padding=1))
            n += 1
        return x

    x = fn.pixel_unshuffle(images, 2)
    for k in range(_cell_net._LEVELS):
        x = two(fn.max_pool2d(x, 2) if k else x)
        levels.append(x)
    levels.pop()
    while levels:
        x = two(torch.cat([fn.interpolate(x, scale_factor=2, mode="nearest"), levels.pop()], 1))
    return torch.sigmoid(fn.conv2d(x, weights[f"w{n}"], weights[f"b{n}"])[:, 0])


class Examples:
    """All layers on the graphics card, and random turned, mirrored and zoomed parts of them with what the network should say there."""

    def __init__(self, layers: list[tuple[str, int, dict]], device: str) -> None:
        self.device = device
        self.images = torch.from_numpy(np.stack([v["images"] for *_, v in layers])).to(device)
        self.cells = [torch.from_numpy(v["cells"]).to(device) for *_, v in layers]
        self.weight = [torch.from_numpy(v["weight"].astype(np.float32)).to(device) for *_, v in layers]
        self.middle = [v["cells"].mean(1) for *_, v in layers]
        self.choice = [v["weight"] / v["weight"].sum() for *_, v in layers]
        now = {k: torch.from_numpy(np.ascontiguousarray(v)).float().to(device) for k, v in _cell_net._weights().items()}
        with torch.no_grad():  # what the present network sees, with both images or with the activity map alone
            likely = [torch.maximum(*(seen(x, now) for x in (im, im[:, [1, 1]]))) for im in (self._values(i[None]) for i in self.images)]
        self.likely = torch.cat(likely)
        groups: dict[str, dict[int, list[int]]] = {}
        for i, (group, site, _) in enumerate(layers):
            groups.setdefault(group, {}).setdefault(site, []).append(i)
        self.groups = [list(g.values()) for g in groups.values()]
        often = np.sqrt([len(g) for g in self.groups])
        self.often = often / often.sum()

    @staticmethod
    def _values(stored: torch.Tensor) -> torch.Tensor:
        return stored.float() / 25 - 4

    def batch(self, rng: np.random.Generator, size: int) -> tuple[torch.Tensor, ...]:
        """Images, 1 in the middle of a cell to 0 at its edge, distance of the edge, how much each place counts."""
        which, turns, places, to = [], [], [], CROP / 2 + rng.uniform(-60, 60, (size, 2))
        for _ in range(size):
            group = self.groups[rng.choice(len(self.groups), p=self.often)]
            site = group[rng.integers(len(group))]
            i = site[rng.integers(len(site))]
            zoom, turn = np.exp(rng.uniform(np.log(0.7), np.log(1.45))), rng.uniform(0, 2 * np.pi) if rng.random() < 0.5 else rng.integers(4) * np.pi / 2
            m = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]) @ np.diag([zoom, zoom * np.exp(rng.normal(0, 0.06))])
            which.append(i)
            turns.append(m @ np.diag([1, rng.choice([-1, 1])]))
            places.append(self.middle[i][rng.choice(len(self.choice[i]), p=self.choice[i])] if rng.random() < 0.7 else rng.uniform(0, _cells._ROWS, 2))
        dev, n = self.device, CROP // 2
        m, back, at, to = (torch.tensor(np.array(v), dtype=torch.float32, device=dev) for v in (turns, np.linalg.inv(turns), places, to))
        line = torch.arange(CROP, device=dev).float()
        source = (torch.stack(torch.meshgrid(line, line, indexing="ij"), -1).reshape(1, -1, 2) - to[:, None]) @ back.transpose(1, 2) + at[:, None]
        known = ((source >= 0) & (source <= _cells._ROWS - 1)).all(-1).reshape(size, 1, CROP, CROP).float()
        grid = ((source.flip(-1) + 0.5) / _cells._ROWS * 2 - 1).reshape(size, CROP, CROP, 2)
        x = fn.grid_sample(self._values(self.images[which]), grid, align_corners=False, padding_mode="border") * known
        likely = fn.avg_pool2d(fn.grid_sample(self.likely[which][:, None], grid, align_corners=False), 2)[:, 0]
        counts = (1 - (1 - UNDRAWN) * ((likely - 0.1) / 0.3).clamp(0, 1)).reshape(-1)

        chance = torch.rand((size, 3), device=dev)
        same = chance[:, 0] < SAME
        faint = ~same & (chance[:, 0] < SAME + FAINT)
        x[same, 1] = x[same, 0]
        x[faint, 0] *= chance[faint, 1, None, None] / 2
        x = x * torch.exp(0.15 * torch.randn((size, 2, 1, 1), device=dev)) + 0.12 * torch.randn((size, 2, 1, 1), device=dev)
        x = x + torch.randn_like(x) * 0.15 * chance[:, 2, None, None, None]

        # each cell in a patch around it, by the distance from its sides
        part = torch.repeat_interleave(torch.arange(size, device=dev), torch.tensor([len(self.cells[i]) for i in which], device=dev))
        corner = (torch.cat([self.cells[i] for i in which]) - at[part][:, None]) @ m[part].transpose(1, 2) + to[part][:, None]
        weight, middle = torch.cat([self.weight[i] for i in which]), corner.mean(1)
        near = ((middle > -25) & (middle < CROP + 25)).all(1)
        corner, middle, weight, part = corner[near], middle[near], weight[near], part[near]
        side = corner.roll(-1, 1) - corner
        out = torch.stack([side[..., 1], -side[..., 0]], -1)
        out = out / (out.norm(dim=-1, keepdim=True) + 1e-9)
        height = ((corner - middle[:, None]) * out).sum(-1)
        out, height = out * torch.where(height < 0, -1.0, 1.0)[..., None], height.abs()
        first = (middle / 2).floor().long() - PATCH // 2
        row, column = (first[:, k, None] + torch.arange(PATCH, device=dev) for k in (0, 1))
        dy, dx = row * 2 + 0.5 - middle[:, :1], column * 2 + 0.5 - middle[:, 1:]
        gap = height[:, :, None, None] - out[..., 0][:, :, None, None] * dy[:, None, :, None] - out[..., 1][:, :, None, None] * dx[:, None, None, :]
        least = gap.amin(1)
        value = (least / height.amin(1).clamp(min=1)[:, None, None]).clamp(0, 1)
        row, column = row[:, :, None].expand(-1, PATCH, PATCH), column[:, None, :].expand(-1, PATCH, PATCH)
        there = (row >= 0) & (row < n) & (column >= 0) & (column < n)
        place = (part[:, None, None] * n + row.clamp(0, n - 1)) * n + column.clamp(0, n - 1)
        weight = weight[:, None, None].expand(-1, PATCH, PATCH)
        close = there & (least > -1.5)
        counts[place[close & (weight == 0)]] = 0.0
        counts[place[close & (weight > 0)]] = weight[close & (weight > 0)]
        likeness = torch.zeros(size * n * n, device=dev).scatter_reduce(0, place[there], value[there], "amax")
        owner = there & (value > 0) & (value >= likeness[place])  # where cells touch, the one whose middle is nearer
        cell, r, c = owner.nonzero(as_tuple=True)
        angle = torch.arange(RAYS, device=dev) * 2 * np.pi / RAYS
        towards = out[cell] @ torch.stack([angle.sin(), angle.cos()])
        edge = torch.ones((size * n * n, RAYS), device=dev)
        edge[place[owner]] = torch.where(towards > 1e-6, gap[cell, :, r, c][..., None] / towards.clamp(min=1e-6), 1e9).amin(1)
        return x, likeness.reshape(size, n, n), edge.reshape(size, n, n, RAYS).permute(0, 3, 1, 2), counts.reshape(size, n, n) * known[:, 0, ::2, ::2]


def train(examples: Examples, widths, steps: int, batch: int = 32, seed: int = 0) -> dict[str, np.ndarray]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Net(widths).to(examples.device)
    optimizer = torch.optim.AdamW(net.parameters(), weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, total_steps=steps, pct_start=0.15)
    losses, begin = [], time.time()
    for step in range(1, steps + 1):
        with torch.no_grad():
            x, likeness, edge, counts = examples.batch(rng, batch)
        said = net(x)
        loss_middle = (fn.binary_cross_entropy_with_logits(said[:, 0], likeness, reduction="none") * counts).mean()
        inner = likeness * (likeness > 0.1) * (counts > 0)
        loss_edge = ((said[:, 1:] - edge.clamp(min=0.7).log()).abs().mean(1) * inner).sum() / (inner.sum() + 1)
        (4 * loss_middle + 0.5 * loss_edge).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        optimizer.step()
        optimizer.zero_grad()
        schedule.step()
        losses.append(torch.stack([loss_middle.detach(), loss_edge.detach()]))
        if step % 500 == 0 or step == steps:
            print(step, torch.stack(losses[-500:]).mean(0).cpu().numpy().round(4), f"{time.time() - begin:.0f} s", flush=True)
    return _cell_net.packed(net.eval().weights())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=Path(_cell_net.__file__).with_name("cell_net.npz"))
    parser.add_argument("--groups", type=Path)
    parser.add_argument("--without", nargs="*", default=[])
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--widths", type=int, nargs=_cell_net._LEVELS, default=WIDTHS)
    args = parser.parse_args()
    groups = json.loads(args.groups.read_text()) if args.groups else {}
    layers = []
    for folder in args.folders:
        for k, paths in sites(folder).items():
            if (group := groups.get(str(k), str(k))) not in args.without:
                layers += [(group, k, v) for layer in read(paths[0]) if (v := training_layer(*layer))]
    print(len({g for g, *_ in layers}), "groups,", len({k for _, k, _ in layers}), "sites,", len(layers), "layers,", sum(len(v["cells"]) for *_, v in layers), "cells", flush=True)
    examples = Examples(layers, "cuda" if torch.cuda.is_available() else "cpu")
    np.savez_compressed(args.out, **train(examples, args.widths, args.steps))


if __name__ == "__main__":
    main()
