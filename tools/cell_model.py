"""Fit the model of calliopy.rois._cells to ROIs that people have drawn, and test it on sites that it has not seen.

    uv run python tools/cell_model.py FOLDER [--write]

FOLDER has a file ``site<k>_exp<n>.npz`` for each two-photon recording, in the order of time, with, for each layer ``<l>`` from 1:
``template_L<l>`` and ``act_map_L<l>`` ``[rows x columns]``; ``roi_indices_L<l>``: the pixels of all ROIs one after the other, 1-based and
column-major; ``roi_start_L<l>``: where each ROI starts, 0-based, and the end. ROI i is the same cell in every file of a site.

Prints the results as text. ``--write`` puts the model fitted to all sites into ``_cell_model.py``.
"""

from __future__ import annotations

import argparse
import itertools
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from calliopy.roiquest._site import USUAL_DIAMETER, Cell, Experiment, SiteCells
from calliopy.rois import _cells
from calliopy.rois._cells import find_cells, outline_at, pixel_shape, typical_diameter

SIZES = (0.85, 1.0, 1.2)
"""The model sees each layer with these errors of the diameter, because the diameter is not known exactly either."""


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


def examples(job) -> tuple[np.ndarray, np.ndarray]:
    """Features of the candidates of a layer, and whether each is a ROI."""
    template, act, drawn, diameter = job
    pixel = pixel_shape(template.shape)
    y, x, outline, features = _cells._candidates(template, act, diameter, pixel)
    found = [_cells._fill(y[i], x[i], outline[i], template.shape, pixel) for i in range(len(y))]
    return features, overlaps(found, drawn, template.shape).max(1) > 0.4


def fit(parts: list[tuple[np.ndarray, np.ndarray]], ridge: float = 2.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Logistic regression with squares; each layer counts the same."""
    x, y = (np.concatenate(v) for v in zip(*parts, strict=True))
    w = np.concatenate([np.full(len(t), 1000 / len(t)) for _, t in parts])
    center, scale = x.mean(0), x.std(0) + 1e-9
    z = np.clip((x - center) / scale, -4, 4)
    z = np.hstack([np.ones((len(z), 1)), z, z**2])
    ridge *= len(parts) / 10

    def loss(b):
        q = z @ b
        slope = z.T @ (w * (1 / (1 + np.exp(-q)) - y))
        slope[1:] += 2 * ridge * b[1:]
        return (w * np.logaddexp(0, -q * (2 * y - 1.0))).sum() + ridge * (b[1:] ** 2).sum(), slope

    return center, scale, minimize(loss, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 800}).x


def use(model) -> None:
    _cells.CENTER, _cells.SCALE, _cells.WEIGHTS = model


def size_from_image(layers, start: float) -> float:
    """Diameter of the likely cells, looked for again with that diameter until it stays."""
    pixel, d = pixel_shape(layers[0][0].shape), start
    for _ in range(4):
        found = [find_cells(t, a, diameter=d, pixel=pixel) for t, a, _ in layers]
        sure = [p for f in found for p, v in zip(f.pixels, f.likely, strict=True) if v > 0.5]
        if len(sure) < 5:
            break
        d = float(np.clip(typical_diameter(sure, pixel), 0.6 * start, 1.7 * start))
    return d


def detection(job) -> dict[str, np.ndarray]:
    """Of each found cell how likely it is, and whether it was drawn; how many were drawn; seconds."""
    (template, act, drawn), diameter, model = job
    use(model)
    begin = time.perf_counter()
    found = find_cells(template, act, diameter=diameter, pixel=pixel_shape(template.shape))
    seconds = time.perf_counter() - begin
    match = overlaps(found.pixels, drawn, template.shape)
    right, taken = np.zeros(len(found.likely), bool), set()
    for i, row in enumerate(match):  # the most likely first
        free = [j for j in np.argsort(-row) if row[j] >= 0.4 and j not in taken]
        if free:
            right[i] = True
            taken.add(free[0])
    return {"likely": found.likely, "right": right, "drawn": np.array(len(drawn)), "seconds": np.array(seconds)}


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
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--together", default="1,2,3,4;5,6;7,8", help="sites of the same project, which are left out together")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    files = sites(args.folder)
    layers = {k: read(p[0]) for k, p in files.items()}
    size = {k: typical_diameter([p for _, _, drawn in v for p in drawn], pixel_shape(v[0][0].shape)) for k, v in layers.items()}
    groups = [[int(s) for s in g.split(",")] for g in args.together.split(";")]
    groups += [[k] for k in files if not any(k in g for g in groups)]
    with ProcessPoolExecutor(args.workers) as pool:
        train = {k: [(t, a, drawn, f * size[k]) for t, a, drawn in v if drawn for f in SIZES] for k, v in layers.items()}
        jobs = [(k, j) for k, v in train.items() for j in v]
        parts: dict[int, list] = {}
        for (k, _), part in zip(jobs, pool.map(examples, [j for _, j in jobs]), strict=True):
            parts.setdefault(k, []).append(part)
        print("Finding cells: tested on projects that the model has not seen. 'size' = diameter by the height of the image.")
        print("site  drawn  size   size found | with the drawn size: found  right | with the size found: found  right | best limit | s per layer")
        everything = []
        for group in groups:
            model = fit([p for k, v in parts.items() if k not in group for p in v])
            use(model)
            for k in (k for k in group if k in layers):
                height = layers[k][0][0].shape[0]
                auto = size_from_image(layers[k], USUAL_DIAMETER * height)
                rows = []
                for d in (size[k], auto):
                    got = list(pool.map(detection, [(v, d, model) for v in layers[k]]))
                    likely, right = (np.concatenate([g[n] for g in got]) for n in ("likely", "right"))
                    n = sum(int(g["drawn"]) for g in got)
                    rows.append((likely, right, n, np.mean([g["seconds"] for g in got])))
                everything.append(rows)
                text = [f"{r[1][r[0] > 0.5].sum() / r[2]:.2f}  {r[1][r[0] > 0.5].mean() if (r[0] > 0.5).any() else 0:.2f}" for r in rows]
                likely, right, n, seconds = rows[1]
                f1 = [2 * right[likely > t].sum() / ((likely > t).sum() + n) for t in np.arange(0.05, 1, 0.05)]
                print(f"{k:4d}  {n:5d}  {size[k] / height:.3f}  {auto / height:.3f} | {text[0]} | {text[1]} | "
                      f"{0.05 * (1 + int(np.argmax(f1))):.2f} (F1 {max(f1):.2f}) | {seconds:.2f}")
        for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
            line = [f"found {sum(r[w][1][r[w][0] > t].sum() for r in everything) / sum(r[w][2] for r in everything):.2f} right "
                    f"{np.concatenate([r[w][1][r[w][0] > t] for r in everything]).mean():.2f}" for w in (0, 1)]
            print(f"all sites, limit {t}: drawn size: {line[0]}; size found: {line[1]}")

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
        if args.write:
            model = fit([p for v in parts.values() for p in v])
            write(model, f"Fitted with ``tools/cell_model.py`` to {sum(len(d) for v in layers.values() for _, _, d in v)} ROIs that people have drawn "
                         f"in {len(files)} sites.")


def write(model, what: str) -> None:
    def numbers(name, values):
        lines = [", ".join(f"{v:.5g}" for v in values[i : i + 8]) for i in range(0, len(values), 8)]
        return f"{name} = np.array([\n    " + ",\n    ".join(lines) + "])\n"

    text = f'"""The numbers of the model that says how likely a candidate is a cell (:mod:`calliopy.rois._cells`).\n\n{what}\n"""\n\nimport numpy as np\n\n'
    text += "".join(numbers(n, v) for n, v in zip(("CENTER", "SCALE", "WEIGHTS"), model, strict=True))
    Path(_cells.__file__).with_name("_cell_model.py").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
