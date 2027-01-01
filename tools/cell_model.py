"""Test the network of calliopy.rois._cell_net, the outline after one click and the following of cells with ROIs that people have drawn.

    uv run python tools/cell_model.py FOLDER --nets NETS

``tools/cell_training.py`` trains the network.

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
from matplotlib.path import Path as Polygon
from scipy.spatial import ConvexHull

from calliopy.roiquest._site import Cell, Experiment, SiteCells
from calliopy.rois import _cell_net
from calliopy.rois._cells import find_cells, outline_at, pixel_shape, typical_diameter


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
    (template, act, drawn), diameter = job
    rng, pixel = np.random.default_rng(0), pixel_shape(template.shape)
    out = []
    for p in drawn:
        r, c = p.mean(0) + rng.uniform(-0.2, 0.2, 2) * diameter / (1, pixel)
        got = outline_at([template, act], r, c, diameter=diameter, pixel=pixel)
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
    parser.add_argument("--limit", type=float, default=0.3)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    files = sites(args.folder)
    groups = [[int(s) for s in g.split(",")] for g in args.groups.split(";")]
    groups += [[k] for k in files if not any(k in g for g in groups)]
    letters = {k: "abcdefghijklmnopqrstuvwxyz"[i] for i, g in enumerate(groups) for k in g}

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
