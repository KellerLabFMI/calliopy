"""Tests for calliopy.responses: the events, the averages, and the window off the screen."""

from __future__ import annotations

import subprocess
import sys
import time

import numpy as np
import pytest
from PySide6.QtGui import QShortcut
from PySide6.QtWidgets import QLabel
from qt_helpers import process
from responses_data import RESPONDS_TO, make_dataset, make_record

from calliopy.io import save_h5, save_mat
from calliopy.responses import open_responses
from calliopy.responses._engine import (
    ALL,
    GRID,
    RUNNING,
    SITTING,
    Dataset,
    event_counts,
    responses,
)
from calliopy.responses._events import find_events


def _saved(folder, name="ds.h5", **options):
    path = folder / name
    (save_h5 if path.suffix == ".h5" else save_mat)(path, {"proj_meta": make_dataset(**options)})
    return path


def _one(record):
    """``proj_meta`` with this recording only."""
    rd, pm = np.empty((1, 1), dtype=object), np.empty((1, 1), dtype=object)
    rd[0, 0] = record
    pm[0, 0] = {"animal": "m", "rd": rd}
    return pm


def _found(**traces):
    times = np.arange(600) / 15
    return {k: np.round(v * 15).astype(int).tolist() for k, v in find_events(traces, times, 1000.0).items()}


def _steps(*places, n=600, high=5.0, low=0.0):
    x = np.full(n, low)
    for a, b in places:
        x[a:b] = high
    return x


# ------------------------------------------------------------------ events
def test_pulses_of_any_name_and_height():
    places = (100, 103), (200, 201), (300, 330)
    assert _found(AirPuff=_steps(*places), Opto=_steps(*places, low=-0.1, high=1.05)) == {"AirPuff": [100, 200, 300], "Opto": [100, 200, 300]}


def test_a_train_of_pulses_is_one_event():
    assert _found(Stim=_steps(*((a, a + 1) for a in range(100, 160, 4)), (300, 302))) == {"Stim": [100, 300]}


def test_noise_constant_and_gradual_traces_are_no_events():
    rng = np.random.default_rng(1)
    assert _found(AirPuff=rng.normal(0, 0.01, 600), LED=np.full(600, 5.02), Analog=np.sin(np.arange(600) / 20), pupil_diam=_steps((100, 200), high=40),
                  Empty=np.full(600, np.nan), CamExp=np.tile([0, 3.3], 300)) == {}


def test_copies_of_a_trace_count_once():
    x = _steps((100, 103))
    assert _found(Stim=x, Stim_cont=_steps((100, 200))) == {"Stim": [100]}
    assert _found(Reward_extended=x) == {"Reward": [100]}


def test_each_number_of_a_code_is_an_event():
    x = _steps((100, 130), high=3.004) + _steps((200, 230), high=5.006) + _steps((300, 330), high=3.0)
    x[199] = 2  # on the way to 5
    assert _found(GratingID=x) == {"GratingID": [100, 200, 300], "GratingID 3": [100, 300], "GratingID 5": [200]}


def test_codes_in_steps_of_half_a_volt():
    """Gratings at 1.5, 2, 2.5 V ...: each is one, also with noise, and none counts twice."""
    noise = np.random.default_rng(0).normal(0, 0.03, 600)
    x = _steps((100, 130), high=1.5) + _steps((200, 230), high=2) + _steps((300, 330), high=2.5) + noise
    assert _found(GratingID=x) == {"GratingID": [100, 200, 300], "GratingID 1.5": [100], "GratingID 2": [200], "GratingID 2.5": [300]}


def test_what_is_on_when_a_stack_begins_is_no_event():
    times = np.arange(600) / 15
    found = find_events({"GratingID": _steps((300, 400), (500, 530), high=3)}, times, 1000.0, [0, 300])
    assert found["GratingID"].tolist() == [times[500]]


def test_the_camera_is_no_event():
    assert _found(CamExp=_steps((100, 200))) == {}


def test_a_code_that_follows_another_one_directly():
    assert _found(GratingID=_steps((100, 200), high=3) + _steps((200, 300), high=4))["GratingID"] == [100, 200]


def test_a_bout_of_running_after_a_second_of_rest():
    x = _steps((100, 160), (165, 200), (300, 301), (400, 500), high=0.05)  # the break is too short, and one step is no bout
    found = _found(Running=x)["Running"]
    assert len(found) == 2 and found == pytest.approx([100, 400], abs=2)
    assert "Running" not in _found(Running=_steps((0, 100), high=0.05))  # running from the start: no onset


# ------------------------------------------------------------------ engine
@pytest.mark.parametrize("name", ["ds.h5", "ds.mat"])
def test_each_cell_responds_to_its_own_event(tmp_path, name):
    data = Dataset(_saved(tmp_path, name))
    assert [(r.site, r.day, r.layers, r.animal) for r in data.recordings] == [(0, 0, (0, 1), "m0"), (1, 0, (0, 1), "m1")]
    assert data.signals == ["act", "spks"] and data.days == 1
    read = [data.read(r) for r in data.recordings]
    assert [len(s.cells) for s in read] == [10, 10] and read[0].rate_assumed is None
    counts = event_counts(read)
    assert list(counts) == ["Running", "AirPuff", "GratingID", "GratingID 1", "GratingID 2", "Perturbation"]
    assert counts["GratingID"] == counts["GratingID 1"] + counts["GratingID 2"]
    for row, event in enumerate(RESPONDS_TO):
        if event:
            r = responses(read, event)
            rows = np.arange(row, 20, 5)  # the same cell of every layer and site
            assert r.n_events == counts[event]
            assert (r.down if row == 2 else r.up)[rows].all()
            assert np.argmax(np.abs(r.size()).reshape(4, 5).mean(axis=0)) == row
            peak = 100 * (-0.3 if row == 2 else 0.8)
            for half in (r.first, r.second, r.mean):
                assert half[rows][:, (GRID > 0.1) & (GRID < 0.3)].mean() == pytest.approx(peak * np.exp(-0.2 / 1.5), rel=0.15)
                assert half[rows][:, GRID < -0.1].mean() == pytest.approx(0, abs=2)


def test_noise_rarely_counts_as_a_response(tmp_path):
    data = Dataset(_saved(tmp_path, sites=6))
    r = responses([data.read(x) for x in data.recordings], "AirPuff")
    assert (r.up | r.down)[3::5].sum() <= 1


def test_choice_of_session_and_mouse(tmp_path):
    data = Dataset(_saved(tmp_path, sites=1))
    read = [data.read(data.recordings[0])]
    every = responses(read, "Perturbation").n_events
    assert every > 4
    assert responses(read, "Perturbation", mouse=RUNNING).n_events == every and responses(read, "Perturbation", mouse=SITTING).n_events == 0
    assert np.isnan(responses(read, "Perturbation", mouse=SITTING).mean).all()
    assert responses(read, "AirPuff", mouse=SITTING).n_events == responses(read, "AirPuff").n_events
    parts = [responses(read, "AirPuff", session=s).n_events for s in ("closed loop", "gratings")]
    assert sum(parts) == responses(read, "AirPuff").n_events and min(parts) > 0


@pytest.mark.parametrize("name", ["ds.h5", "ds.mat"])
def test_one_cell_agrees_with_the_overview(tmp_path, name):
    data = Dataset(_saved(tmp_path, name))
    summary = data.read(data.recordings[1])
    for cell in (summary.cells[0], summary.cells[6]):
        one = data.read_cell(cell)
        for event in ("AirPuff", "Running", "GratingID 2"):
            single = one.single[event][one.chosen(event)]
            r = responses([summary], event)
            assert len(single) == r.n_events
            at = summary.cells.index(cell)
            if cell.layer == 0:
                np.testing.assert_allclose(single.mean(axis=0), r.mean[at], atol=1e-3)
            else:  # its frames are later, so an event can go to the next frame
                assert np.corrcoef(single.mean(axis=0), r.mean[at])[0, 1] > 0.9
    assert one.activity.size == one.times.size == 9000 and one.times[0] == pytest.approx(1.016)


def test_an_event_near_the_end_of_a_stack_is_left_out(tmp_path):
    rec = make_record(np.random.default_rng(0))
    rec["AirPuff_extended"][:] = 0
    for a in (4440, 4300, 4520, 200):  # the first stack ends at 4500
        rec["AirPuff_extended"][0, a:a + 2] = 5
    save_h5(tmp_path / "ds.h5", {"proj_meta": _one(rec)})
    data = Dataset(tmp_path / "ds.h5")
    summary = data.read(data.recordings[0])
    assert event_counts([summary])["AirPuff"] == 2
    one = data.read_cell(summary.cells[0])
    assert one.chosen("AirPuff").tolist() == [True, True, False, False]


def test_widefield_by_area_at_100_frames_per_second(tmp_path):
    data = Dataset(_saved(tmp_path, sites=1, layers=1, fs=100.0, n=60000, aux_rate=10000.0, widefield=True, stated=False))
    summary = data.read(data.recordings[0])
    assert summary.rate_assumed == 10000 and summary.areas == ["VISp"] * 3 + ["RSP"] * 2
    labels = summary.places[0]["labels"]
    assert labels.tolist() == [[-1, 1, -1, 3, -1], [0, -1, 2, -1, 4]]  # anterior is up
    for row, event in enumerate(RESPONDS_TO):
        if event:
            assert np.argmax(np.abs(responses([summary], event).size())) == row


def test_places_of_the_cells_on_the_image(tmp_path):
    data = Dataset(_saved(tmp_path, sites=1))
    places = data.read(data.recordings[0]).places
    assert places[0]["image"].shape == (10, 20)
    assert places[0]["labels"][:4, 1].tolist() == [1, 1, 1, -1] and places[1]["labels"][0, 1] == 6


def test_a_cell_that_is_not_there_has_no_response(tmp_path):
    pm = make_dataset(sites=1, layers=1)
    rec = pm[0, 0]["rd"][0, 0]
    rec["act"][1] = np.nan
    for i, roi in enumerate(rec["ROIinfo"].flat):
        roi["present"] = float(i != 1)
    save_h5(tmp_path / "ds.h5", {"proj_meta": pm})
    data = Dataset(tmp_path / "ds.h5")
    summary = data.read(data.recordings[0])
    r = responses([summary], "Running")
    assert summary.present.tolist() == [True, False, True, True, True]
    assert np.isnan(r.mean[1]).all() and not r.up[1] and np.isfinite(r.mean[0]).all()


def test_a_dataset_without_cells_is_refused(tmp_path):
    save_h5(tmp_path / "eeg.h5", {"proj_meta": _one({"act": np.zeros((3, 9)), "fs": 1000.0})})
    with pytest.raises(ValueError, match="no cells"):
        Dataset(tmp_path / "eeg.h5")


def test_everything_together_is_what_the_choices_add_up_to(tmp_path):
    data = Dataset(_saved(tmp_path, sites=1))
    read = [data.read(data.recordings[0])]
    whole = responses(read, "AirPuff", session=ALL)
    a, b = (responses(read, "AirPuff", session=s) for s in ("closed loop", "gratings"))
    np.testing.assert_allclose((a.mean * a.n_events + b.mean * b.n_events) / whole.n_events, whole.mean, atol=1e-3)


# ------------------------------------------------------------------ window
@pytest.fixture
def opened():
    windows = []

    def wait(win):
        """Until everything is read and drawn."""
        end = time.monotonic() + 60
        while win.data is None or win._waiting or win._reading or win._stale or win._cell_wanted or win._cell_reading:
            assert time.monotonic() < end and "error" not in win.status._label.text()
            process()
            time.sleep(0.005)
            if win.data is None and win._opening is None:
                break
        return win

    def start(path):
        windows.append(open_responses(path))
        return wait(windows[-1])

    start.wait = wait
    yield start
    for win in windows:
        win.close()


def _shown_rows(win):
    return [s.cells[i].row for s, i in win.rows]


def test_window_sorts_by_an_event_and_shows_a_cell(opened, tmp_path):
    win = opened(_saved(tmp_path, days=2))
    assert not win.problems._messages and win.status._label.text() == "All read"
    assert [c.event for c in win.columns] == ["Running", "AirPuff", "GratingID", "Perturbation"]  # not each grating
    assert _shown_rows(win)[:4] == [1] * 4 and len(win.rows) == 20  # by running
    win.columns[1].button.click()
    assert _shown_rows(win)[:4] == [0] * 4 and win.order.text() == "AirPuff"
    assert win.columns[1].share.text().startswith("20 %")
    win._clicked_row(2.5)
    opened.wait(win)
    s, i = win.rows[2]
    assert win.cell == s.cells[i] == win.one.cell and len(win.columns[1].days) == 1  # the other time point
    assert win.columns[1].cell_curve.yData.max() > 60 and win.columns[0].cell_curve.yData.max() < 20
    win.step(-1)
    assert win.cell == win.rows[1][0].cells[win.rows[1][1]]
    win.step(-100)
    assert win._row_of(win.cell) == 0
    opened.wait(win)
    win._clicked_event("AirPuff", 3.2)
    low, high = win.raw.viewRange()[0]
    assert low < win.one.events["AirPuff"][3] < high < low + 50


def test_cells_with_one_or_two_events_are_in_the_heat_map(tmp_path):
    data = Dataset(_saved(tmp_path, sites=1, layers=1, n=3000))  # AirPuff: one in each session
    s = data.read(data.recordings[0])
    both = responses([s], "AirPuff")
    assert both.n_events == 2 and np.isfinite(both.second).all() and not np.allclose(both.first, both.second)
    one = responses([s], "AirPuff", "gratings")
    assert one.n_events == 1 and np.array_equal(one.second, one.mean) and np.array_equal(one.first, one.mean)


def test_the_chosen_cell_is_marked_however_thin_its_row_is(opened, tmp_path):
    win = opened(_saved(tmp_path, sites=12, layers=2, n=3000))
    win.step(50)
    row = win._row_of(win.cell)
    column = win.columns[0]
    height = column.heat.getViewBox().height() / len(win.rows)
    top, bottom = (line.value() for line in column.marks)
    assert top < row + 0.5 < bottom and (bottom - top) * height >= 6
    assert column.arrows.isVisible() and set(column.arrows.getData()[1]) == {row + 0.5}
    (x,), (y,) = win.place.ring.getData()
    assert win.place.labels[int(y), int(x)] == win.read[win.cell.recording].cells.index(win.cell)


def test_help_says_what_the_keys_do(opened, tmp_path):
    win = opened(_saved(tmp_path))
    win.help_button.click()
    texts = [w.text() for w in win.help.findChildren(QLabel)]
    assert {"Keys", "Mouse", "↓ or →", "Next cell, in the order of the heat maps"} <= set(texts)
    first = win.help
    win.show_help()
    assert win.help is first  # not a second one
    first.close()
    win.show_help()
    assert win.help is not first and win.help.exists()
    keys = {s.key().toString(): s for s in win.findChildren(QShortcut) if s.parent() is win}
    assert set(keys) == {"Down", "Right", "Up", "Left", "PgDown", "PgUp", "F1"}
    row = win._row_of(win.cell)
    keys["PgDown"].activated.emit()
    keys["Left"].activated.emit()
    assert win._row_of(win.cell) == row + 9


def test_window_choices(opened, tmp_path):
    win = opened(_saved(tmp_path, days=2))
    win.site.set_text("Site 2, m1")
    win._picked(win.site)
    assert {s.recording.site for s, _ in win.rows} == {1} and len(win.rows) == 10
    cell = win.cell
    win.day.set_text("2")
    win._picked(win.day)
    assert win.cell.recording.day == 1 and (win.cell.row, win.cell.layer) == (cell.row, cell.layer)
    before = win.shown["AirPuff"].n_events
    win.session.set_text("gratings")
    win._picked(win.session)
    assert 0 < win.shown["AirPuff"].n_events < before
    win.event_list.choose([win.event_list.texts().index(next(t for t in win.event_list.texts() if t.startswith("GratingID 2 ")))])
    win._choose_events()
    assert [c.event for c in win.columns] == ["GratingID 2"]
    win.signal_box.set_text("Spikes")
    win._picked(win.signal_box)
    opened.wait(win)
    assert win.signal == "spks" and len(win.rows) == 10 and "spikes" in win.scale_title.text()


def test_window_of_widefield_rois(opened, tmp_path):
    win = opened(_saved(tmp_path, sites=1, layers=1, fs=100.0, n=60000, aux_rate=10000.0, widefield=True, stated=False))
    assert win.order.text() == "By area" and _shown_rows(win) == [3, 4, 0, 1, 2]
    assert [name for _, name in win._area_ticks()] == ["RSP", "VISp"]
    assert "10000" in win.status._label.text() and "ROI 4 (RSP)" in win.name.text()
    win._clicked_place(1)
    assert win.cell.row == 1


def test_window_says_what_is_wrong(opened, tmp_path):
    save_h5(tmp_path / "eeg.h5", {"proj_meta": _one({"act": np.zeros((3, 9)), "fs": 1000.0})})
    win = opened(tmp_path / "eeg.h5")
    assert "no cells" in win.problems._messages[0]


def test_window_without_events_shows_the_cells(opened, tmp_path):
    rec = make_record(np.random.default_rng(0))
    for name in ("Running", "Running_smoothed", "AirPuff_extended", "GratingID", "Perturbation"):
        rec[name][:] = 0
    save_h5(tmp_path / "ds.h5", {"proj_meta": _one(rec)})
    win = opened(tmp_path / "ds.h5")
    assert not win.columns and "No stimulus" in win.nothing.text() and not win.problems._messages
    assert win.one.activity.size == 9000


def test_program_ends_with_the_one_that_opened_it(tmp_path):
    path = _saved(tmp_path, sites=1)
    viewer = subprocess.Popen([sys.executable, "-m", "calliopy.responses", "--attached", str(path)], stdin=subprocess.PIPE)
    time.sleep(1)
    assert viewer.poll() is None
    viewer.stdin.close()
    viewer.wait(60)
