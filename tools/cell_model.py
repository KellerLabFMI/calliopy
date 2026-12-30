"""Train the network of calliopy.rois._cell_net with ROIs that people have drawn, and test it on sites that it has not seen.

    uv run python tools/cell_model.py FOLDER --nets NETS                  # test
    uv run --with torch python tools/cell_model.py FOLDER --nets NETS --train a   # train without the sites of group a
    uv run --with torch python tools/cell_model.py FOLDER --train all           # train with all, and write cell_net.npz

FOLDER has a file ``site<k>_exp<n>.npz`` for each two-photon recording, in the order of time, with, for each layer ``<l>`` from 1:
``template_L<l>`` and ``act_map_L<l>`` ``[rows x columns]``; ``roi_indices_L<l>``: the pixels of all ROIs one after the other, 1-based and
column-major; ``roi_start_L<l>``: where each ROI starts, 0-based, and the end. ROI i is the same cell in every file of a site.

Sites of the same project are a group (``--groups``: 1,2,3,4;5,6 are the groups a and b, every other site has its own). The test uses, for
each site, the network trained without its group: ``NETS/a.npz``, ``NETS/b.npz``, ...

Many ROIs are only a part of a cell, because they were made with a box and a threshold. So the network learns, and is judged with,
the convex hull of each ROI.
"""

from __future__ import annotations

import argparse
import itertools
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
from matplotlib.path import Path as Polygon
from scipy.spatial import ConvexHull

from calliopy.roiquest._site import Cell, Experiment, SiteCells
from calliopy.rois import _cell_net, _cells
from calliopy.rois._cells import find_cells, outline_at, pixel_shape, typical_diameter

WIDTHS = (24, 32, 48, 64)
"""Channels of the network at each level."""
CROP = 192


def read(path: Path) -> list[tuple[np.ndarray, np.ndarray, list[np.ndarray]]]:
    """Per layer: template, activity map, ROIs as ``(n, 2)`` pixels."""
    out = []
    with np.load(path) as z:
        for k in range(1, int(z["n_layers"]) + 1):
            images = [z[f"{name}_L{k}"].astype(np.float32) for name in ("template", "act_map")]
            index, start = z[f"roi_indices_L{k}"].astype(int) - 1, z[f"roi_start_L{k}"]
            px = np.column_stack([index % images[0].shape[0], index // images[0].shape[0]])
            out.append((*images, [px[a:b] for a, b in itertools.pairwise(start)]))
    return out


def sites(folder: Path) -> dict[int, list[Path]]:
    found: dict[int, dict[int, Path]] = {}
    for p in folder.glob("site*_exp*.npz"):
        k, n = map(int, re.findall(r"\d+", p.stem))
        with np.load(p) as z:
            if "act_map_L1" in z.files:
                found.setdefault(k, {})[n] = p
    return {k: [v[n] for n in sorted(v)] for k, v in sorted(found.items())}


def overlaps(found: list[np.ndarray], drawn: list[np.ndarray], shape) -> np.ndarray:
    """Intersection by union, ``[found x drawn]``."""
    a, b = (np.zeros((len(x), shape[0] * shape[1]), np.float32) for x in (found, drawn))
    for flat, cells in ((a, found), (b, drawn)):
        for i, p in enumerate(cells):
            flat[i, p[:, 0] * shape[1] + p[:, 1]] = 1
    both = a @ b.T
    return both / np.maximum(a.sum(1)[:, None] + b.sum(1)[None] - both, 1)


def corners(roi: np.ndarray, pixel: float) -> np.ndarray:
    """Corners of the convex hull of a ROI, with square pixels."""
    q = np.concatenate([(roi + (a, b)) * (1, pixel) for a in (-0.5, 0.5) for b in (-0.5, 0.5)])
    return q[ConvexHull(q).vertices]


def whole(roi: np.ndarray, pixel: float) -> np.ndarray:
    """The pixels in the convex hull of a ROI."""
    low = roi.min(0)
    grid = np.argwhere(np.ones(roi.max(0) - low + 1)) + low
    return grid[Polygon(corners(roi, pixel)).contains_points(grid * (1, pixel))]


# ---------------------------------------------------------------------------------- training
def crop(layer: dict, rng: np.random.Generator) -> tuple[np.ndarray, ...]:
    """A turned, mirrored and zoomed part of a layer; what the network should say there; where it has data."""
    zoom = np.exp(rng.uniform(np.log(0.75), np.log(1.4)))
    turn = rng.uniform(0, 2 * np.pi) if rng.random() < 0.5 else rng.integers(4) * np.pi / 2
    m = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]) @ np.diag([zoom, zoom * np.exp(rng.normal(0, 0.06))])
    if rng.random() < 0.5:
        m = m @ np.diag([1, -1])
    cells, size = layer["cells"], layer["images"].shape[1:]
    at = cells[rng.integers(len(cells))].mean(0) if rng.random() < 0.7 else rng.uniform(0, size)
    to = CROP / 2 + rng.uniform(-60, 60, 2)
    back = np.linalg.inv(m)
    x = np.stack([ndi.affine_transform(im, back, at - back @ to, (CROP, CROP), order=1, cval=np.nan) for im in layer["images"]])
    known = np.isfinite(x[0])
    x = np.nan_to_num(x)
    if rng.random() < 0.12:  # files without an activity map
        x[1] = x[0]
    x = x * np.exp(rng.normal(0, 0.15, (2, 1, 1))) + rng.normal(0, 0.12, (2, 1, 1)) + rng.normal(0, rng.uniform(0, 0.15), x.shape)

    n = CROP // 2
    row, column = np.mgrid[:n, :n] * 2 + 0.5
    angle = np.arange(_cell_net.RAYS) * 2 * np.pi / _cell_net.RAYS
    rays = np.stack([np.sin(angle), np.cos(angle)])
    middle, edge = np.zeros((n, n)), np.ones((_cell_net.RAYS, n, n))
    for cell in cells:
        q = (cell - at) @ m.T + to
        low = np.maximum(np.floor((q.min(0) - 1) / 2).astype(int), 0)
        high = np.minimum(np.ceil((q.max(0) + 2) / 2).astype(int), n)
        if (high <= low).any():
            continue
        side = np.roll(q, -1, 0) - q
        out = np.column_stack([side[:, 1], -side[:, 0]]) / (np.hypot(*side.T)[:, None] + 1e-9)
        out *= np.sign(((q - q.mean(0)) * out).sum(1, keepdims=True) + 1e-12)
        here = np.s_[low[0] : high[0], low[1] : high[1]]
        gap = (q * out).sum(1) - np.stack([row[here], column[here]], -1) @ out.T  # [rows x columns x sides], positive inside
        value = np.clip(gap.min(-1) / max(((q - q.mean(0)) * out).sum(1).min(), 1), 0, 1)  # 1 in the middle, 0 at the edge
        new = value > middle[here]
        towards = out @ rays
        far = np.where(towards > 1e-6, gap[..., None] / np.where(towards > 1e-6, towards, 1), 1e9).min(-2)
        middle[here][new] = value[new]
        edge[:, *here][:, new] = far[new].T
    return x, middle, edge, known[::2, ::2]


def train(layers: dict[int, list[dict]], steps: int, seed: int = 0) -> dict[str, np.ndarray]:
    """The weights for :func:`calliopy.rois._cell_net.network`. Each site is seen equally often."""
    import torch
    from torch import nn
    from torch.nn import functional as fn

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    def two(a, b):
        parts = [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU()]
        return nn.Sequential(*parts, nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU())

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.down = nn.ModuleList(two(a, b) for a, b in itertools.pairwise((8, *WIDTHS)))
            self.up = nn.ModuleList(two(a + b, a) for a, b in reversed(list(itertools.pairwise(WIDTHS))))
            self.last = nn.Conv2d(WIDTHS[0], 1 + _cell_net.RAYS, 1)
            nn.init.zeros_(self.last.weight)
            with torch.no_grad():
                self.last.bias[0], self.last.bias[1:] = -3, float(np.log(_cell_net.CELL / 2))

        def forward(self, x):
            x, levels = fn.pixel_unshuffle(x, 2), []
            for k, block in enumerate(self.down):
                x = block(fn.max_pool2d(x, 2) if k else x)
                levels.append(x)
            for block, other in zip(self.up, levels[-2::-1], strict=True):
                x = block(torch.cat([fn.interpolate(x, scale_factor=2, mode="nearest"), other], 1))
            return self.last(x)

    net = Net()
    optimizer = torch.optim.AdamW(net.parameters(), weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, total_steps=steps, pct_start=0.15)
    names, losses, begin = list(layers), [], time.time()
    for step in range(1, steps + 1):
        some = [layers[names[rng.integers(len(names))]] for _ in range(8)]
        x, middle, edge, known = (torch.from_numpy(np.stack(v)).float() for v in
                                  zip(*(crop(v[rng.integers(len(v))], rng) for v in some), strict=True))
        said = net(x)
        loss_middle = (fn.binary_cross_entropy_with_logits(said[:, 0], middle, reduction="none") * known).mean()
        weight = middle * (middle > 0.1)
        loss_edge = ((said[:, 1:] - edge.clamp(min=0.7).log()).abs().mean(1) * weight).sum() / (weight.sum() + 1)
        (4 * loss_middle + 0.5 * loss_edge).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        optimizer.step()
        optimizer.zero_grad()
        schedule.step()
        losses.append((loss_middle.item(), loss_edge.item()))
        if step % 100 == 0:
            print(step, np.round(np.mean(losses[-100:], 0), 4), f"{time.time() - begin:.0f} s", flush=True)

    # each convolution and the normalisation after it become one convolution
    net.eval()
    parts = [m for block in (*net.down, *net.up) for m in block if not isinstance(m, nn.ReLU)]
    out = {}
    for n, (c, b) in enumerate(itertools.batched(parts, 2)):
        gain = b.weight / torch.sqrt(b.running_var + b.eps)
        out[f"w{n}"], out[f"b{n}"] = c.weight * gain[:, None, None, None], b.bias - b.running_mean * gain
    n = len(parts) // 2
    out[f"w{n}"], out[f"b{n}"] = net.last.weight, net.last.bias
    x = np.stack([crop(layers[names[0]][0], rng)[0]]).astype(np.float32)
    out = {k: v.detach().numpy() for k, v in out.items()}
    likely = torch.sigmoid(net(torch.from_numpy(x)))[0, 0].detach().numpy()
    print(f"largest difference between torch and numpy: {np.abs(_cell_net.network(x[0], out)[0] - likely).max():.1e}")
    return _cell_net.packed(out)


def training_layers(files: dict[int, list[Path]]) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for k, paths in files.items():
        for template, act, drawn in itertools.chain.from_iterable(map(read, paths)):
            pixel = pixel_shape(template.shape)
            if cells := [corners(p, pixel) for p in drawn if len(p) > 3]:
                images = _cells._network_images(template, act, None, pixel)[0].astype(np.float32)
                out.setdefault(k, []).append({"images": images, "cells": cells})
    return out


# ---------------------------------------------------------------------------------- tests
def detection(job) -> dict[str, np.ndarray]:
    """Of each found cell how likely it is, and whether it is a drawn one, by overlap and by place; how many were drawn; seconds."""
    (template, act, drawn), diameter, net = job
    with np.load(net) as z:
        weights = _cell_net.unpacked(dict(z))
    _cell_net._weights = lambda: weights
    pixel = pixel_shape(template.shape)
    begin = time.perf_counter()
    found = find_cells(template, act, pixel=pixel, min_likely=0.03)
    seconds = time.perf_counter() - begin
    hulls = [whole(p, pixel) for p in drawn]
    a, b = (np.array([p.mean(0) * (1, pixel) for p in v]).reshape(-1, 2) for v in (found.pixels, hulls))
    near = 1 - np.hypot(*(a[:, None] - b[None]).transpose(2, 0, 1)) / diameter
    out = {"likely": found.likely, "drawn": np.array(len(drawn)), "seconds": np.array(seconds)}
    for name, match, least in (("overlap", overlaps(found.pixels, hulls, template.shape), 0.4), ("place", near, 0.5)):
        right, taken = np.zeros(len(found.likely), bool), set()
        for i, row in enumerate(match):  # the most likely first
            free = [j for j in np.argsort(-row) if row[j] >= least and j not in taken]
            if free:
                right[i] = True
                taken.add(free[0])
        out[name] = right
    return out


def score(likely: np.ndarray, right: np.ndarray, drawn: int, limit: float) -> str:
    """Found and right at the best limit and at ``limit``, and the average precision."""
    order = np.argsort(-likely, kind="stable")
    hits, count = np.cumsum(right[order]), np.arange(1, len(order) + 1)
    k = int(np.argmax(2 * hits / (count + drawn)))
    precision = np.maximum.accumulate((hits / count)[::-1])[::-1]
    here = likely >= limit
    return (f"{hits[k] / drawn:.2f} {hits[k] / count[k]:.2f} (limit {likely[order][k]:.2f})  {(precision * right[order]).sum() / drawn:.2f}  "
            f"{right[here].sum() / drawn:.2f} {right[here].mean() if here.any() else 0:.2f}")


def one_click(job) -> np.ndarray:
    """Overlap of the outline found after a click near the middle of each ROI with the ROI."""
    (template, _, drawn), diameter = job
    rng, pixel = np.random.default_rng(0), pixel_shape(template.shape)
    out = []
    for p in drawn:
        r, c = p.mean(0) + rng.uniform(-0.2, 0.2, 2) * diameter / (1, pixel)
        got = outline_at(template, r, c, diameter=diameter, pixel=pixel)
        out.append(overlaps([got], [p], template.shape)[0, 0] if len(got) else 0.0)
    return np.array(out)


def following(job) -> np.ndarray:
    """``[cells x days x 5]``: distance from the place chosen by a person in diameters, the same if all cells moved alike, here, sure, day."""
    paths, layer, diameter = job
    days = [read(p)[layer] for p in paths]
    shape = days[0][0].shape
    ones = np.ones((*shape, 1), bool)
    exps = [Experiment(k, paths[k], [t], [a], ones, [[]]) for k, (t, a, _) in enumerate(days)]
    site = SiteCells(exps, [[]], diameter)
    cells: list[Cell] = site.placed(0, 0, days[0][2])
    out = np.zeros((len(cells), len(days) - 1, 5))
    scale = np.array([1, site.pixel]) / diameter
    start = np.array([p.mean(0) for p in days[0][2]])
    for e in range(1, len(days)):
        true = np.array([p.mean(0) for p in days[e][2]])
        alike = start + np.median(true - start, axis=0)
        for k, c in enumerate(cells):
            out[k, e - 1] = (np.hypot(*((c.center(e) - true[k]) * scale)), np.hypot(*((alike[k] - true[k]) * scale)), c.here[e], not c.doubts()[e], e)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--nets", type=Path, default=Path("nets"))
    parser.add_argument("--groups", default="1,2,3,4;5,6;7,8", help="sites of the same project, which are left out together")
    parser.add_argument("--train", help="letter of the group to leave out, or 'all'")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--limit", type=float, default=0.3)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    files = sites(args.folder)
    groups = [[int(s) for s in g.split(",")] for g in args.groups.split(";")]
    groups += [[k] for k in files if not any(k in g for g in groups)]
    letters = {k: "abcdefghijklmnopqrstuvwxyz"[i] for i, g in enumerate(groups) for k in g}
    if args.train:
        weights = train(training_layers({k: v for k, v in files.items() if letters[k] != args.train}), args.steps)
        to = Path(_cell_net.__file__).with_name("cell_net.npz") if args.train == "all" else args.nets / f"{args.train}.npz"
        to.parent.mkdir(exist_ok=True)
        np.savez_compressed(to, **weights)
        return

    layers = {k: read(p[0]) for k, p in files.items()}
    size = {k: typical_diameter([p for _, _, drawn in v for p in drawn], pixel_shape(v[0][0].shape)) for k, v in layers.items()}
    with ProcessPoolExecutor(args.workers) as pool:
        print("Finding cells: tested on projects that the network has not seen. Found and right at the best limit, average precision, "
              f"found and right at the limit {args.limit}")
        print("site  drawn | right = overlap of 0.4 with the whole cell | right = middle within half a diameter | s per layer")
        for k, v in layers.items():
            whole_size = typical_diameter([whole(p, pixel_shape(t.shape)) for t, _, drawn in v for p in drawn], pixel_shape(v[0][0].shape))
            got = list(pool.map(detection, [(x, whole_size, args.nets / f"{letters[k]}.npz") for x in v]))
            likely, overlap, place = (np.concatenate([g[n] for g in got]) for n in ("likely", "overlap", "place"))
            n = sum(int(g["drawn"]) for g in got)
            print(f"{k:4d}  {n:5d} | {score(likely, overlap, n, args.limit)} | {score(likely, place, n, args.limit)} | "
                  f"{np.mean([g['seconds'] for g in got]):.2f}", flush=True)

        print("\nOne click: overlap with the ROI drawn there (median, part above 0.5)")
        for k, v in layers.items():
            got = np.concatenate(list(pool.map(one_click, [(x, size[k]) for x in v if x[2]])))
            print(f"{k:4d}  {np.median(got):.2f}  {(got > 0.5).mean():.2f}")

        print("\nFollowing from the first day; distance from the place chosen by a person, in diameters")
        print("site  cells x days | within 0.25  within 0.5 | if all moved alike: within 0.25  0.5 | said to be doubtful | wrong (> 0.5) but not doubtful")
        for k, p in files.items():
            got = np.concatenate([g.reshape(-1, 5) for g in pool.map(following, [(p, z, size[k]) for z in range(len(layers[k])) if layers[k][z][2]])])
            off, alike, _here, sure, _day = got.T
            print(f"{k:4d}  {len(got):5d} | {(off < 0.25).mean():.3f}  {(off < 0.5).mean():.3f} | {(alike < 0.25).mean():.3f}  {(alike < 0.5).mean():.3f} | "
                  f"{1 - sure.mean():.3f} | {((off > 0.5) & (sure > 0)).mean():.3f} | median {np.median(off):.3f}")


if __name__ == "__main__":
    main()
