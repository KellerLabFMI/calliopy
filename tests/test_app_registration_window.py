"""The window of Check registration: what it shows, suggests, calculates and saves."""

import itertools
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from qt_helpers import FakeDialogs, errors, info_text, process
from test_app_fix_reg import _cell, log_of
from test_app_twophoton import _cells, _raw, _rois, _write_bin, _write_lvd, site  # noqa: F401  (fixture)
from test_app_window import choose
from test_robust_registration import N, recording
from test_widefield_registration import blobs, similarity_matrix
from unprotected import raw_data_open

from calliopy.app import _regcheck as rc
from calliopy.app import calc_act, register_exp, run
from calliopy.io import MatStruct, load_mat, save_mat, update_mat
from calliopy.protect import ProtectedError
from calliopy.twophoton import Averaging


@pytest.fixture
def registered(site):  # noqa: F811
    """ExpID 10, two layers in two files, registered, with ROIs and their activity; layer 2 jumps in frames 51 and 52."""
    data, _ = recording(2)
    record(site, data)
    path = site.adata_path(10)
    dx = [np.array(v) for v in _cells(load_mat(path)["dx"])]
    dx[1][50:52] = 30
    update_mat(path, {"dx": _cell(dx), "ROIs": _rois()})
    calc_act(site, 10)
    return site


def record(site, data):  # noqa: F811
    frames = np.stack(data, axis=3).transpose(2, 3, 0, 1).reshape(2 * N, *data[0].shape[:2])
    with raw_data_open():
        for name, part in zip(_raw(site, 10, 11), np.split(frames, 2), strict=True):
            _write_bin(Path(name), part)
            _write_lvd(Path(name.replace("_ch525.bin", ".lvd")), N)
    register_exp(site, 10)


@pytest.fixture
def window(registered):
    wins = []

    def make(q=None, exp=10, threaded=False):
        win = run(registered, block=False, dialogs=FakeDialogs(q), threaded=threaded)
        wins.append(win)
        choose(win, exp=exp)
        win.on_check_reg()
        return win, win.registration

    yield make
    for w in wins:
        w.dialogs.q["Check registration"] = "Close without saving"
        w.close()


def shifts(site, exp_id=10):  # noqa: F811
    ad = load_mat(site.adata_path(exp_id))
    return [np.array(v) for v in _cells(ad["dx"])]


# ---------------------------------------------------------------------------------- calculations
def test_jumps_are_found_also_if_there_are_many():
    rng = np.random.default_rng(0)
    dx = [np.round(rng.normal(0, 1, (1000, 1))) for _ in range(2)]
    dy = [d[::-1].copy() for d in dx]
    dx[1][300:450] += 80  # 15 %: 5 SD would be about 140 pixels
    limit = rc.jump_limit(dx, dy)
    marks = rc.find_jumps(dx, dy, limit)
    assert limit == rc.LEAST_LIMIT and marks.sum(axis=1).tolist() == [0, 150]
    assert rc.runs(marks[1]).tolist() == [[300, 450]] and rc.runs(marks[0]).shape == (0, 2)


def test_suggestion_and_new_registration(registered):
    before = registered.adata_path(10).read_bytes()
    check = rc.load_check(registered, 10)
    assert check.n_layers == 2 and check.starts == [0, N // 2] and check.has_activity
    assert rc.summary(check) == ("2 jumps", "warning")
    found = rc.suggest(registered, check)
    assert found.kind == "fix" and "Layer 2: 2 frames jump" in found.text and "Layer 1" not in found.text
    new = rc.register_robust(registered, check, found.plan)
    rest = np.delete(np.arange(N), [50, 51])
    assert np.abs(new.dx[1] - check.dx[1])[rest].max() <= 2 and np.abs(np.diff(new.dx[1], axis=0)).max() <= 3 and new.match.shape == (2, 2)
    assert registered.adata_path(10).read_bytes() == before  # nothing is saved yet
    rc.save_registration(registered.adata_path(10), new)
    np.testing.assert_array_equal(shifts(registered)[1], new.dx[1])
    assert "Fix registration, smooth path (all_layers_together: " in log_of(registered.adata_path(10))[-1]
    assert rc.suggest(registered, rc.load_check(registered, 10)).kind == "good"


def test_a_real_movement_is_not_a_jump(site):  # noqa: F811
    record(site, recording(20, jolt=(15, 25, 25, 24, 15))[0])
    check = rc.load_check(site, 10)
    marks = rc.find_jumps(check.dx, check.dy, rc.jump_limit(check.dx, check.dy))
    assert marks[:, 121:124].all()
    assert rc.suggest(site, check).kind == "good"
    check.dx[1][122] -= 8  # of the same movement, one frame in one layer is wrong
    assert rc.suggest(site, check).text.startswith("Layer 2: 1 frame jumps\nSuggested")


def test_doubts_about_a_new_registration():
    rng, plan = np.random.default_rng(1), SimpleNamespace(reliable=True, averaging=0, agreement=[0.7])
    together = np.cumsum(rng.integers(-1, 2, (1000, 1)), axis=0).astype(float)

    def doubts(dx, *, layers=False, match=((0.5, 0.6), (0.5, 0.6))):
        new = rc.NewRegistration(dx, [0 * v for v in dx], {}, rc.Averaging(layers, 1), np.array(match), ({}, {}))
        return rc.doubts(new, plan)

    dx = [together + 4, together + rng.integers(-1, 2, (1000, 1))]  # a layer may lie elsewhere
    assert doubts(dx) == ""
    assert "layer 2 fit worse" in doubts(dx, match=((0.5, 0.6), (0.5, 0.5)))
    dx[1][300:400] += 45
    assert "10% of the frames" in doubts(dx)
    assert doubts([together], match=((0.5,), (0.5,))) == ""
    lost = together.copy()
    lost[300:400] += 45
    assert doubts([lost, lost], layers=True) == "100 frames jump"
    plan.reliable = False
    assert "70%" in doubts([together])


def test_many_real_movements(site, monkeypatch):  # noqa: F811
    """More places with jumps than are looked at: the others are judged by those."""
    jolt = np.zeros(100, dtype=int)
    jolt[[0, 1, 2, 30, 31, 32, 60, 61, 62, 90, 91, 92]] = 25
    record(site, recording(20, jolt=tuple(jolt))[0])
    monkeypatch.setattr(rc, "MOST_PLACES", 2)
    check = rc.load_check(site, 10)
    assert rc.find_jumps(check.dx, check.dy, rc.jump_limit(check.dx, check.dy)).any(axis=0).sum() >= 12
    assert rc.suggest(site, check).kind == "good"
    for first in (120, 150, 180, 210):
        check.dx[1][first : first + 3] -= 50
    assert "Layer 2: 12 frames jump" in rc.suggest(site, check).text


def test_a_few_frames_that_are_off_are_no_reason_for_a_fix(site):  # noqa: F811
    record(site, recording(20)[0])
    check = rc.load_check(site, 10)
    check.dx[1][::3] += 4
    assert rc.suggest(site, check).kind == "good"
    check.dx[1][::3] += 4
    assert "Layer 2: about" in rc.suggest(site, check).text


def test_experiments_without_a_registration(registered):
    assert "Register data" in rc.load_check(registered, 20).reason
    assert [e.exp_id for e in rc.site_entries(registered, [20])] == [10, 20]  # the whole site
    update_mat(registered.adata_path(10), {"mean_data": np.zeros((3, 3))})
    assert rc.load_check(registered, 10).word == "z stack"


# ---------------------------------------------------------------------------------- two-photon
def test_propose_calculate_compare_save_undo(window, registered):
    win, r = window({"Calculate activity again": "Keep the old one"})
    page, old = r.two_photon, shifts(registered)
    assert r.pages.currentWidget() is page and r.list.words() == ["2 jumps", "not registered"]
    page.look_button.click()
    assert page.suggestion.kind == "fix" and page.calculate_button.isVisible() and not page.save_button.isVisible()
    page.calculate_button.click()
    process()
    assert page.new is not None and page.save_button.isVisible() and not page.calculate_button.isVisible()
    assert all(p.isVisible() for p in page._all_pictures()) and r.list.words()[0] == "new, not saved"
    np.testing.assert_array_equal(shifts(registered)[1], old[1])  # only shown
    assert not page.marks.any() and page.jumps_text.text() == "no jumps" and not page.next_button.isEnabled()  # of the new one
    assert "0 frames jump, was 2" in page.text.text() and len(page.match_curves) == 4
    assert page.plots[1].vb.viewRange()[1][1] < 20 and page.match_curves[3].yData.min() > 0.5
    page.whose.set_text("Jumps of the saved one")
    page.mark()
    page.next_jump(1)
    assert page.frame == 50 and page.jumps_text.text() == "2 frames" and page.plots[1].vb.viewRange()[1][1] > 25
    page.which.set_text("New, larger")
    page.place()
    assert [p.isVisible() for p in page._all_pictures()] == [False, False, True, True]
    page.save_button.click()
    process()
    assert shifts(registered)[1].max() < 20 and r.list.words()[0] == "no jumps"
    assert "still that of the old registration: exp 10" in info_text(win)
    assert not page.pictures[1][0].isVisible() and page.undo_button.isVisible()
    page.undo_button.click()
    process()
    np.testing.assert_array_equal(shifts(registered)[1], old[1])
    assert "Undo the last registration fix" in log_of(registered.adata_path(10))[-1]
    assert not page.undo_button.isVisible() and not errors(win) and not errors(r)


def test_activity_is_calculated_again(window, registered):
    old = np.array(_cells(_cells(load_mat(registered.adata_path(10))["ROIs"])[1])[0]["activity"])
    win, r = window({"Calculate activity again": "Calculate"})
    r.two_photon.look_button.click()
    r.two_photon.calculate_button.click()
    r.two_photon.save_button.click()
    process()
    new = np.array(_cells(_cells(load_mat(registered.adata_path(10))["ROIs"])[1])[0]["activity"])
    assert not np.array_equal(new[50:52], old[50:52]) and not errors(win)


def test_other_averaging_discard_and_close(window, registered):
    win, r = window()
    page = r.two_photon
    page.look_button.click()
    page.averaging.set_text("Average of all layers and 3 frames")
    page.calculate_button.click()
    process()
    assert page.new.averaging == Averaging(True, 3)
    np.testing.assert_array_equal(page.new.dx[0] - page.new.dx[0][0], page.new.dx[1] - page.new.dx[1][0])
    assert not r.close() and r.exists()  # the new registration is not saved: it asks
    assert not win.close() and win.exists() and r.exists()  # also when calliopy is closed
    page.discard_button.click()
    assert page.new is None and page.calculate_button.isVisible() and r.close()
    win.on_check_reg()
    assert win.registration is not r and win.registration.exists()


def test_places_in_the_recording(window):
    _, r = window()
    page = r.two_photon
    page.next_jump(1)
    assert page.frame == 50 and page.show_box.text() == "Frames at the cursor"
    at_jump = page.pictures[0][1].values.copy()
    page.go_to(10)
    assert page.frame_box.value() == 11 and not np.array_equal(at_jump, page.pictures[0][1].values)
    for mode in page.show_box.items():
        page.show_box.set_text(mode)
        page.show_mode()
        assert page.pictures[0][0].values.ndim == (3 if mode == "Frames over the template" else 2)
    page.limit.setValue(100)
    assert not page.next_button.isEnabled()


def test_without_raw_files_it_shows_what_is_there(window, registered):
    with raw_data_open():
        for file in registered.raw_data_dir.rglob("*T11*.bin"):
            file.unlink()
    _, r = window()
    assert r.two_photon.look_button.isVisible()
    r.two_photon.next_jump(1)
    assert "needs the raw files" in r.two_photon.text.text() and not r.two_photon.calculate_button.isVisible()
    assert not errors(r)


def test_a_protected_file_is_not_changed(window, registered, monkeypatch):
    from calliopy.app import _registration_window as module

    _, r = window()
    r.two_photon.look_button.click()
    r.two_photon.calculate_button.click()

    def refuse(path):
        raise ProtectedError("not in this version")

    monkeypatch.setattr(module, "check_write", refuse)
    before = registered.adata_path(10).read_bytes()
    r.two_photon.show_fix()
    assert not r.two_photon.save_button.isEnabled() and "not in this version" in r.two_photon.why_not.text()
    r.save_new(10)  # also if it is asked to
    assert "not in this version" in errors(r)[-1] and registered.adata_path(10).read_bytes() == before


def test_with_threads(window):
    import time

    win, r = window(threaded=True)
    for button in (None, r.two_photon.look_button, r.two_photon.calculate_button):
        if button is not None:
            button.click()
        end = time.time() + 60
        while r._waiting or win.jobs.active() or (button is r.two_photon.calculate_button and r.two_photon.new is None):
            assert time.time() < end
            win.drain()
            r.poll()
            process()
            time.sleep(0.01)
    assert r.two_photon.new is not None and not errors(r)


def _until(r, ready):
    import time

    end = time.time() + 60
    while not ready():
        assert time.time() < end
        r.owner.drain()
        r.poll()
        process()
        time.sleep(0.01)


def test_raw_files_are_read_only_when_asked_and_once(window, registered, monkeypatch, caplog):
    shutil.copy(registered.adata_path(10), registered.adata_path(20))
    calls, load = [], rc.load_check
    monkeypatch.setattr(rc, "load_check", lambda where, e: (calls.append(e), load(where, e))[1])
    caplog.set_level("INFO", "calliopy")
    _, r = window(threaded=True)
    page = r.two_photon

    def show(e):
        r.list.choose([[10, 20].index(e)])
        r._selected()
        _until(r, lambda: page.check is not None and page.check.exp_id == e and not r._waiting)

    def files():
        return [m for m in caplog.messages if ".bin" in m]

    _until(r, lambda: page.look is not None and not r._waiting and all(r.list.words()))
    assert set(r.looks) == {10, 20}
    before = len(calls)
    for e in (20, 10):
        show(e)
        assert page.pictures[0][0].values is not None and page.look_button.isVisible() and "2 frames jump" in page.text.text()
    assert len(calls) == before and not files()  # both were kept, and only the adata files were read
    page.next_jump(1)
    _until(r, lambda: not r._waiting)
    assert len(files()) == 2 and all("to show images of it" in m for m in files())
    for e in (20, 10):
        show(e)
    assert page.frame == 50 and page.look.mode == "Frames at the cursor" and len(files()) == 2
    page.look_button.click()
    assert page.bar.isVisible() and page.text.text().startswith("Registers pieces")
    r.list.choose([1])
    r._selected()  # it goes on
    _until(r, lambda: 10 in r.suggestions and not r._waiting)
    show(10)
    assert page.suggestion.kind == "fix" and page.match_curves and not page.bar.isVisible()
    assert len(files()) == 2 and not errors(r)


def test_images_with_pixels_that_are_not_square_fill_their_place(window, monkeypatch):
    load = rc.load_check

    def long(where, e):
        check = load(where, e)
        wide = [np.repeat(t, 2, axis=1) for t in check.template]  # one side of a pixel is half the other
        return replace(check, template=wide, act_map=wide) if isinstance(check, rc.TwoPhotonCheck) else check

    monkeypatch.setattr(rc, "load_check", long)
    _, r = window(threaded=True)
    page = r.two_photon
    _until(r, lambda: page.look is not None and not r._waiting)
    for _ in range(5):
        process()

    def ranges():
        return [np.round(np.array(p.view.viewRange())).tolist() for p in page.pictures[0]]

    height, width = page.check.template[0].shape
    whole = [[0, width], [0, height]]
    assert ranges() == [whole] * 2
    first = page.pictures[0][0]
    first.view.scaleBy((0.5, 0.5))
    first.view.sigRangeChangedManually.emit([True, True])
    assert ranges()[0] == ranges()[1] != whole
    r.resize(r.width() - 100, r.height())
    process()
    assert ranges()[0] == ranges()[1] != whole  # it stays


def test_images_have_no_gaps_and_leave_the_rest_to_the_shifts(window):
    _, r = window()
    r.resize(1700, 1000)
    for _ in range(5):
        process()
    page = r.two_photon
    row = page.pictures[0]
    gaps = [b.geometry().left() - a.geometry().right() - 1 for a, b in itertools.pairwise(row)]
    assert set(gaps) == {page.tiles.gap}
    view = row[0]._area
    assert abs(view.width() - view.height()) <= 2
    assert row[0].width() > 300 and page.area.height() > 250


# ---------------------------------------------------------------------------------- widefield
@pytest.fixture
def widefield(site):  # noqa: F811
    """ExpID 10, and 20 of the same site moved by 12 and 9 pixels but registered with no movement."""
    move = similarity_matrix(1.0, 1.0, (12.0, -9.0))
    first, second = blobs(96, 112, seed=3), blobs(96, 112, move, seed=3)
    site.adata_path(10).parent.mkdir(parents=True, exist_ok=True)
    save_mat(site.adata_path(10), {"first_frame": first, "tform": np.zeros((0, 0)), "registration_parameters": MatStruct(status="ORIGIN")})
    save_mat(site.adata_path(20), {"first_frame": second, "tform": np.eye(3), "ROIs": _cell([1.0, 2.0]),
                                   "registration_parameters": MatStruct(status="FAILED", similarity=0.1)})
    return site


@pytest.fixture
def wid_window(widefield):
    win = run(widefield, block=False, dialogs=FakeDialogs(), threaded=False)
    choose(win, exp=20)
    win.on_check_reg()
    yield win, win.registration
    win.dialogs.q["Check registration"] = "Close without saving"
    win.close()


def test_widefield_automatic(wid_window, widefield):
    win, r = wid_window
    page, path = r.widefield, widefield.adata_path(20)
    assert r.pages.currentWidget() is page and r.list.words() == ["first", "failed 0.10"]
    assert not page.save_button.isEnabled()
    page.try_button.click()
    assert page.new.similarity > 0.95 and page.save_button.isEnabled() and r.list.words()[1] == "new, not saved"
    before = path.read_bytes()
    page.save_button.click()  # it has ROIs: it asks, and Cancel is the default
    assert path.read_bytes() == before and page.new is not None
    win.dialogs.q["Save registration"] = "Save and delete ROIs"
    page.save_button.click()
    ad = load_mat(path)
    assert ad["registration_parameters"]["registration_type"] == "automatic" and "ROIs" not in ad
    assert page.new is None and page.pair.similarity > 0.95 and not errors(r)
    for mode in page.show_box.items():
        page.show_box.set_text(mode)
        page.draw()
        assert page.right.isVisible() == (mode == "Side by side")


def test_widefield_by_hand(wid_window):
    _, r = wid_window
    page = r.widefield
    r.show_exp(10)
    assert page.pair is None and not page.panel.isEnabled()
    r.show_exp(20)
    page.by_hand.setChecked(True)
    assert page.show_box.text() == "Side by side"
    tform = rc.register_again(page.pair).tform  # moving to fixed
    for x, y in ((40.0, 40.0), (70.0, 60.0)):
        fx, fy, _ = tform @ (x, y, 1)
        page._clicked(0, fx - 0.5, fy - 0.5)
        assert page.new is None  # one place, and a half
        page._clicked(1, x - 0.5, y - 0.5)
    assert page.new.kind == "manual" and page.new.similarity > 0.95
    np.testing.assert_allclose(page.new.tform, tform, atol=1e-6)
    page.remove_button.click()
    assert page.new is None and len(page.points) == 1
    assert not errors(r)


def test_widefield_images_are_not_calculated_in_the_gui_thread(widefield, monkeypatch):
    import threading

    here, calls, aligned, again = threading.get_ident(), [], rc.aligned, rc.register_again
    go = threading.Event()

    def note(name, fn):
        def wrapped(*args, **kwargs):
            calls.append((name, threading.get_ident()))
            if name == "register":
                assert go.wait(60)
            return fn(*args, **kwargs)
        return wrapped

    monkeypatch.setattr(rc, "aligned", note("align", aligned))
    monkeypatch.setattr(rc, "register_again", note("register", again))
    win = run(widefield, block=False, dialogs=FakeDialogs(), threaded=True)
    try:
        choose(win, exp=20)
        win.on_check_reg()
        r, page = win.registration, win.registration.widefield
        _until(r, lambda: page.left.values is not None)
        n = len(calls)
        page.draw()
        assert len(calls) == n  # what is known is not calculated again
        page.try_button.click()
        assert not page.try_button.isEnabled()
        r.show_exp(10)  # another experiment can be shown while it registers
        _until(r, lambda: page.pair is None and page.left.values is not None)
        r.show_exp(20)
        _until(r, lambda: page.pair is not None and page.left.values is not None)
        assert r.waits("try")
        go.set()
        _until(r, lambda: not r._waiting)
        assert page.new.similarity > 0.95 and page.try_button.isEnabled() and page.match_text.text().startswith("Match 0.9")
        assert {name for name, _ in calls} == {"align", "register"} and here not in {ident for _, ident in calls}
        assert not errors(r)
    finally:
        go.set()
        win.dialogs.q["Check registration"] = "Close without saving"
        win.close()


def test_widefield_registration_stops_when_asked():
    from calliopy.twophoton._robust import Stopped

    image = blobs(96, 112, seed=3)
    with pytest.raises(Stopped):
        rc.register_again(rc.WidPair("", "a", "b", image, image, np.eye(3), "", np.nan), stop=lambda: True)


def test_light_is_evened_out_quickly():
    """A large image: with a full 2-D convolution this took seconds, in which the window did not respond."""
    import time

    y, x = np.mgrid[:1080, :1080]
    image = (1000 * (1 + x / 1080) * (1 + 0.1 * np.sin(y / 3))).astype(np.uint16)
    pair = rc.WidPair("", "a", "b", image, image, np.eye(3), "", np.nan)
    start = time.perf_counter()
    fixed, moving = rc.aligned(pair, None)
    assert time.perf_counter() - start < 1.5
    inside = fixed[60:-60, 60:-60]
    assert abs(inside[:, 0].mean() - inside[:, -1].mean()) < 0.01 and 0.05 < inside[:, 0].std() < 0.09  # the slope is gone, the lines are not
    np.testing.assert_array_equal(fixed, moving)
    assert np.all(rc._even_out(np.zeros((30, 30)), 5) == 1)
