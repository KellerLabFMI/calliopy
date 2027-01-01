"""A made-up merged dataset in which it is known what each cell responds to."""

from __future__ import annotations

import numpy as np

from calliopy.io import MatStruct

FS = 15.0
N = 9000  # frames, in two stacks
RESPONDS_TO = ("AirPuff", "Running", "GratingID 2", "", "Perturbation")  # by row; the third with less activity


def _speed(onsets, n, dt):
    x = np.zeros(n)
    for a in onsets:
        x[a:a + int(4 / dt)] = 0.05  # V per sample at 1000 samples/s
    return x


def make_record(rng, *, fs=FS, n=N, aux_rate=1000.0, widefield=False, stated=True, late=0.0):
    """One layer. ``late``: its frames come this much later than those of the first one, in s."""
    dt = 1 / fs
    at = np.arange(int(10 / dt), n - int(10 / dt), int(20 / dt))  # one event every 20 s, in turn
    on = {"Running": at[0::4], "AirPuff": at[1::4], "GratingID": at[2::4], "Perturbation": at[3::4]}
    traces = {"Running": _speed(on["Running"], n, dt) * 1000 / aux_rate, "AirPuff_extended": np.zeros(n), "GratingID": np.full(n, 0.004), "Perturbation": np.zeros(n)}
    for a in on["AirPuff"]:
        traces["AirPuff_extended"][a:a + 3] = 4.7
    for i, a in enumerate(on["GratingID"]):
        traces["GratingID"][a:a + int(2 / dt)] = 1.003 + i % 2
    for a in on["Perturbation"]:
        traces["Perturbation"][a:a + int(1 / dt)] = 1.0
        traces["Running"][a - int(3 / dt):a + int(3 / dt)] = 0.05 * 1000 / aux_rate  # running before and during it
    on["Running"] = np.sort(np.concatenate((on["Running"], on["Perturbation"] - int(3 / dt))))
    on["GratingID 2"] = on["GratingID"][1::2]
    shape = np.exp(-np.arange(int(4 / dt)) * dt / 1.5)
    act = 1 + rng.normal(0, 0.05, (len(RESPONDS_TO), n))
    for row, event in enumerate(RESPONDS_TO):
        for a in on.get(event, ()):
            act[row, a:a + shape.size] += (-0.3 if row == 2 else 0.8) * shape
    traces["Running_smoothed"] = traces["Running"]
    traces["pupil_diam"] = 30 + 5 * np.sin(np.arange(n) / 50)
    rois = np.empty((1, len(act)), dtype=object)
    for i in range(len(act)):
        if widefield:
            rois[0, i] = MatStruct(indices=np.array([[1.0], [2.0]]), ML_index=float(i - 2), AP_index=float(i % 2), name=f"r{i}", Allen_acronym="VISp" if i < 3 else "RSP")
        else:  # 3 pixels each, in MATLAB's order by column of an image of 10 x 20
            rois[0, i] = MatStruct(indices=np.arange(3, dtype=float)[:, None] + 1 + 10 * i)
    record = MatStruct(act=act.astype(np.float32), ROIinfo=rois, frame_times=((np.arange(n) * dt + 1 + late) * aux_rate)[None],
                       nbr_frames=np.array([[n // 2, n - n // 2]], dtype=float), timepoint=1.0)
    names = np.empty((2, 1), dtype=object)
    names[:, 0] = ["closed loop", "gratings"]
    record["session"] = names
    for k, v in traces.items():
        record[k] = v[None].astype(np.float32)
    if not widefield:
        record["template"] = rng.random((10, 20))
        record["spks"] = np.abs(act - 1)
    if stated:
        record["aux_rate_hz"] = aux_rate
    return record


def make_dataset(*, sites=2, layers=2, days=1, seed=0, **options):
    """``proj_meta``, for :func:`calliopy.io.save_h5` or :func:`~calliopy.io.save_mat`."""
    rng = np.random.default_rng(seed)
    out = np.empty((1, sites), dtype=object)
    for s in range(sites):
        rd = np.empty((layers, days), dtype=object)
        for z in range(layers):
            for d in range(days):
                rd[z, d] = make_record(rng, late=z * 0.016, **options)
        out[0, s] = MatStruct(animal=f"m{s}", ExpGroup=float(s + 1), rd=rd)
    return out
