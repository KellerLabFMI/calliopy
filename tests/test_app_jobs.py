"""The list of jobs of the calliopy window: order, estimated time, removing, closing."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
from qt_helpers import errors, info_text
from test_app_session import _exp_log, site  # noqa: F401  (fixture)
from test_app_window import choose, open_window, state  # noqa: F401  (fixture)
from unprotected import raw_data_open

import calliopy.app as kpkg
from calliopy._progress import following, part, report
from calliopy.app import _twophoton
from calliopy.app._dispatch import ExpResult
from calliopy.app._jobs import LAST_STOP, Job, JobList, duration_text
from calliopy.app._site import check_unchanged, file_state
from calliopy.explog import exp_log_to_sqlite
from calliopy.io import load_mat, save_h5, save_mat
from calliopy.io._guard import changing
from calliopy.twophoton._streaming import ArrayFrames


def wait_for(what, timeout=20):
    end = time.monotonic() + timeout
    while not what():
        assert time.monotonic() < end
        time.sleep(0.005)


class Steps:
    """Stands for a step: each experiment waits until it is let go."""

    def __init__(self):
        self.started, self.go = [], threading.Semaphore(0)

    def __call__(self, exp_id):
        self.started.append(exp_id)
        assert self.go.acquire(timeout=20)
        return [ExpResult(exp_id, ("step",), None, None)]


# ---------------------------------------------------------------- without a window
def test_jobs_run_one_after_the_other():
    step, ended = Steps(), []
    jobs = JobList(ended.append)
    first, second, third = Job("A", "a", [1, 2], step), Job("B", "b", [3], step), Job("C", "a", [4], step)
    for job in (first, second, third):
        jobs.add(job)
    wait_for(lambda: step.started == [1])
    assert jobs.held([1, 2, 3, 9]) == {1: "A", 2: "A", 3: "B"} and jobs.held([1, 3], "b") == {3: "B"}
    jobs.remove(third)  # has not begun
    step.go.release()
    wait_for(lambda: step.started == [1, 2])
    assert jobs.held([1, 2]) == {2: "A"}
    step.go.release(2)
    wait_for(lambda: not jobs.works)
    assert step.started == [1, 2, 3] and ended == [first, second] and jobs.jobs == [first, second]
    jobs.add(Job("D", "a", [5], step))  # after all had ended
    step.go.release()
    wait_for(lambda: len(ended) == 3)
    jobs.forget_ended(1)
    assert [j.title for j in jobs.jobs] == ["D"]


def test_a_running_job_stops_after_the_present_experiment():
    step, ended = Steps(), []
    jobs = JobList(ended.append)
    job = Job("A", "a", [1, 2, 3], step)
    jobs.add(job)
    wait_for(lambda: step.started == [1])
    jobs.remove(job)
    step.go.release()
    wait_for(lambda: ended == [job])
    assert job.state == "stopped" and job.n_done == 1 and step.started == [1]


def test_errors():
    def run(exp_id):
        if exp_id == 1:
            raise OSError("no file")
        return [ExpResult(exp_id, (), None, None)]

    jobs = JobList(lambda job: None, threaded=False)
    job, after = Job("A", "a", [1, 2], run), Job("B", "a", [3], run)
    jobs.add(job)
    jobs.add(after)
    assert job.state == "failed" and job.n_done == 2 and isinstance(job.results[0].error, OSError)
    assert after.state == "done"  # an error stops neither its own job nor the next


def test_estimated_time(tmp_path, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr("calliopy.app._jobs.time.monotonic", lambda: now[0])
    left = []

    def run(exp_id):
        left.append(jobs.time_left(job))
        now[0] += {1: 100, 2: 1, 3: 50}[exp_id]
        if exp_id != 2:  # there was nothing to do for 2
            (tmp_path / str(exp_id)).write_text("x")
        return []

    jobs = JobList(lambda job: None, threaded=False)
    job = Job("A", "a", [1, 2, 3], run, sizes=lambda ids: {1: 1000, 2: 1000, 3: 1000}, path_of=lambda e: tmp_path / str(e))
    jobs.add(job)
    assert left == [None, pytest.approx(200), pytest.approx(100)]
    assert jobs.speeds == {"a": pytest.approx(0.075)}  # the last ones count more, and only those that changed a file
    waiting = Job("B", "a", [1, 2], run, size_of={1: 2000, 2: 0})
    jobs.jobs.append(waiting)
    assert jobs.time_left(waiting) == pytest.approx(150)
    unknown = Job("C", "other", [1], run)
    jobs.jobs.append(unknown)
    assert jobs.time_left(waiting) == pytest.approx(150) and jobs.time_left(unknown) is None
    waiting.state, waiting.began = "running", now[0] - 400
    assert jobs.time_left(waiting) is None and jobs.late(waiting) == "longer than expected"


def test_time_from_the_progress_of_a_step(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr("calliopy.app._jobs.time.monotonic", lambda: now[0])
    seen = []

    def run(exp_id):
        for share in (0.01, 0.25, 0.5):
            now[0] += 1000 * share
            report(share)
            seen.append(jobs.time_left(job))
        now[0] += 59
        seen.append((jobs.late(job), jobs.time_left(job)))
        now[0] += 121
        seen.append((jobs.late(job), jobs.time_left(job)))
        return []

    jobs = JobList(lambda job: None, {"a": 0.1}, threaded=False)  # as if it took 100 s
    job = Job("A", "a", [1, 2], run, sizes=lambda ids: {1: 1000, 2: 2000})
    jobs.add(job)
    first = seen[:5]
    assert first[0] == pytest.approx(90 + 200)  # too early to tell from the progress
    assert first[1] == pytest.approx(260 * 3 + 260 * 4 * 2)  # the second one is as fast as the first
    assert first[2] == pytest.approx(760 + 760 * 2 * 2)
    assert first[3] == ("", pytest.approx(760 - 59 + 760 * 2 * 2))
    assert first[4] == ("no progress for 3 min", None)
    assert seen[5] == pytest.approx(190)  # the second one begins anew
    report(0.5)  # nobody listens


def test_parts_of_a_progress():
    seen = []
    with following(seen.append):
        with part(0, 0.5), part(0.5, 1):
            report(0.5)
        report(1)
    assert seen == [0.375, 1]


def test_what_the_window_says_about_a_running_job(open_window):  # noqa: F811
    win = open_window()
    job = Job("Calculate activity", "activity", [340007], lambda e: [], whose="340007", state="running", share=0.43)
    job.began, job.moved = time.monotonic() - 440, time.monotonic()
    win.jobs.jobs.append(job)
    win._show_jobs()
    assert win._job_line(job) == ("Calculate activity: 340007", ("43 %, 10 min", "active"))
    assert win.jobs_text.text().startswith("All done in about 10 min")
    job.moved -= 300
    win._show_jobs()
    assert win._job_line(job)[1] == ("no progress", "warning")
    assert win.jobs_text.text() == "Calculate activity: no progress for 5 min. When it is done is not known."
    win.jobs.jobs.clear()


def test_time_of_a_job_that_saves_nothing(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr("calliopy.app._jobs.time.monotonic", lambda: now[0])

    def run(exp_id):
        now[0] += 100
        return [ExpResult(exp_id, (), None, None)] if exp_id == 1 else []  # 2 needs none

    jobs = JobList(lambda job: None, threaded=False)
    kind = "new registration"
    waiting = Job("A", kind, [1], run, size_of={1: 24_000_000_000})
    jobs.jobs.append(waiting)
    assert jobs.time_left(waiting) == pytest.approx(312)  # a first guess
    jobs.jobs.clear()
    jobs.add(Job("A", kind, [1, 2], run, sizes=lambda ids: {1: 1000, 2: 1000}))
    assert jobs.speeds == {kind: pytest.approx(0.1)}


def test_much_faster_than_before():
    jobs = JobList(lambda job: None, {"a": 0.6})
    job = Job("A", "a", [1, 2, 3], lambda e: [], size_of={1: 1000, 2: 1000, 3: 1000})
    jobs._learn(job, 1, 50.0)  # the old speed does not count any more
    assert jobs.speeds["a"] == pytest.approx(0.05)
    jobs._learn(job, 2, 70.0)
    assert jobs.speeds["a"] == pytest.approx(0.06)
    jobs._learn(job, 3, 600.0)  # nor when it gets much slower
    assert jobs.speeds["a"] == pytest.approx(0.6)


def test_first_guess_from_the_size_of_the_files():
    jobs = JobList(lambda job: None)
    job = Job("A", "register", [1, 2], lambda e: [], size_of={1: 24 * 10**9, 2: 0})
    jobs.jobs.append(job)
    assert jobs.time_left(job) == pytest.approx(120)


def test_duration_text():
    assert [duration_text(s) for s in (None, 5, 600, 3599, 4800)] == ["time unknown", "1 min", "10 min", "1 h", "1 h 20 min"]


# ---------------------------------------------------------------- two that change the same file
def test_check_unchanged(tmp_path):
    path = tmp_path / "Adata-S1-T1.mat"
    check_unchanged(path, file_state(path))
    before = file_state(path)
    path.write_bytes(b"1")
    with pytest.raises(RuntimeError, match="was made by someone else"):
        check_unchanged(path, before)
    before = file_state(path)
    os.utime(path, (before[1] + 1, before[1] + 1))
    check_unchanged(path, before)  # a file server shows the time a little later
    os.utime(path, (before[1] + 60, before[1] + 60))
    with pytest.raises(RuntimeError, match="was changed by someone else"):
        check_unchanged(path, before)


def test_registration_does_not_replace_what_someone_else_has_made(site, monkeypatch):  # noqa: F811
    path = site.adata_path(40)
    frames = ArrayFrames([np.zeros((4, 4, 2000), np.int16)])
    monkeypatch.setattr(_twophoton, "_present", lambda fnames, *a: list(range(len(fnames))))
    monkeypatch.setattr(_twophoton, "_ini_layer_settings", lambda *a: (1, 0, 0))
    monkeypatch.setattr(_twophoton, "_open_channel", lambda *a: (frames, np.array([2000])))

    def register(*args, **kwargs):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"with ROIs")
        return {}

    monkeypatch.setattr(_twophoton, "register_bin_frames", register)
    monkeypatch.setattr(type(site), "exp_info", lambda self, e: {"fnames": ["S1-T40_ch525.bin"]})
    with pytest.raises(RuntimeError, match="made by someone else"):
        _twophoton.register_bin_exp(site, 40)
    assert path.read_bytes() == b"with ROIs"


# ---------------------------------------------------------------- in the window
@pytest.fixture
def steps(monkeypatch):
    step = Steps()
    monkeypatch.setattr(kpkg, "register_exp", lambda _site, ids, **kw: step(ids[0]), raising=False)
    monkeypatch.setattr(kpkg, "calc_act", lambda _site, ids, **kw: step(ids[0]), raising=False)
    return step


def test_more_jobs_while_one_runs(open_window, steps):  # noqa: F811
    win = open_window(q={"Register data": "Only this animal (6)"}, threaded=True)
    choose(win, exp=30)
    win.on_register()
    wait_for(lambda: win.drain() or steps.started == [20])
    win.on_calc_act()  # the selected one
    wait_for(lambda: win.drain() or not win.busy)
    assert win.job_list.texts() == ["Register data: 1 of 5, AA_1", "Calculate activity: 30"]
    win.on_register()
    wait_for(lambda: win.drain() or not win.busy)
    assert "in the list of jobs already" in win.dialogs.kinds("msgbox")[-1][2] and len(win.jobs.jobs) == 2
    win.on_roi_data()  # its adata is about to change
    assert win.dialogs.kinds("msgbox")[-1][1] == "ROI data"
    win.mouse_box.set_text("AA_10")  # look at something else meanwhile
    win.on_mouse()
    assert state(win, "load") == "normal"
    win.job_list.choose([1])
    win._show_jobs()
    assert win.remove_button.text() == "Remove"
    win.on_remove_job()
    win.job_list.choose([0])
    win._show_jobs()
    assert win.remove_button.text() == "Stop after this experiment"
    win.on_remove_job()
    assert win.job_list.words() == ["stops after this one"] and not win.remove_button.isEnabled()
    steps.go.release()
    win.wait()
    assert steps.started == [20] and win.job_list.words()[0].startswith("stopped ")
    assert "4 experiments were not processed" in info_text(win) and not errors(win)
    assert win.session.mouse == "AA_10"


@pytest.mark.parametrize("answer", ["Close when all are done", "Close after this experiment"])
def test_closing_waits_for_the_jobs(open_window, steps, answer):  # noqa: F811
    win = open_window(q={"Register data": "Only this animal (6)"}, threaded=True)
    choose(win, exp=30)
    win.on_register()
    wait_for(lambda: win.drain() or steps.started == [20])
    assert not win.close() and not win.closing  # Cancel
    win.dialogs.q["calliopy"] = answer
    assert not win.close() and win.closing
    win.on_stay_open()
    assert not win.closing
    win.close()
    steps.go.release(6)
    wait_for(lambda: win.drain() or not win.exists())
    assert steps.started == ([20] if answer.endswith("experiment") else [20, 30, 32, 40, 50])


PROGRAM = """
import sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PySide6.QtCore import QTimer
import calliopy.io._h5 as h5
import calliopy.io._update as update
from calliopy.app import run
from calliopy.app._site import Site

folder, when = Path(sys.argv[1]), sys.argv[2]
file, ready = folder / f"a.{sys.argv[3]}", threading.Event()

def slow(write):
    def written(*a, **k):
        write(*a, **k)
        ready.set()
        time.sleep(0.5)
    return written

for writer in (update._UpdateWriter, h5._H5Writer):
    writer.write = slow(writer.write)

def step(exp_id):
    if when == "computing":
        with ThreadPoolExecutor(4) as pool:  # as in the registration
            ready.set()
            for _ in range(100000):
                list(pool.map(lambda i: np.sort(np.arange(100000.0)).std(), range(16)))
    update.update_mat(file, {"a": 7.0, "c": 7.0})
    update.update_mat(file, {"b": 7.0})
    return []

class Dialogs:
    def questdlg(self, title, message, buttons, default=None):
        return "Stop jobs and close now"

def close():
    timer.stop()
    print("asked", time.time(), flush=True)
    win.close()

win = run(Site(folder / "raw", folder / "adata", folder / "explog.sqlite"), block=False, dialogs=Dialogs())
win.add_job("Step", "step", [30, 31], step)
timer = QTimer()
timer.timeout.connect(lambda: ready.is_set() and close())
timer.start(20)
win.mainloop()
print("closed", time.time(), flush=True)
"""


@pytest.mark.parametrize(("when", "save", "ending"), [("computing", save_mat, "mat"), ("saving", save_mat, "mat"), ("saving", save_h5, "h5")])
def test_stopping_the_jobs_leaves_whole_files(tmp_path, when, save, ending):
    exp_log_to_sqlite(_exp_log(), tmp_path / "explog.sqlite")
    save(tmp_path / f"a.{ending}", {"a": 1.0, "b": 1.0})
    for name in ("program", "raw", "adata"):
        (tmp_path / name).mkdir()
    program = tmp_path / "program" / "close_now.py"
    program.write_text(PROGRAM, encoding="utf-8")
    done = subprocess.run([sys.executable, program, tmp_path, when, ending], capture_output=True, text=True, timeout=60, check=False)
    ended = time.time()
    assert done.returncode == 0, done.stderr
    asked, closed = (float(line.split()[1]) for line in done.stdout.splitlines())
    assert closed - asked < 10 and ended - closed < 10  # Python really ends
    # what was begun is finished, and nothing else is begun
    assert load_mat(tmp_path / f"a.{ending}") == ({"a": 7.0, "b": 1.0, "c": 7.0} if when == "saving" else {"a": 1.0, "b": 1.0})


def test_jobs_are_stopped_at_once(open_window, steps):  # noqa: F811
    win = open_window(q={"Register data": "Only this animal (6)", "calliopy": "Stop jobs and close now"}, threaded=True)
    choose(win, exp=30)
    win.on_register()
    wait_for(lambda: win.drain() or steps.started == [20])
    win.close()
    wait_for(lambda: win.drain() or not win.exists())
    steps.go.release(6)
    wait_for(lambda: not win.jobs.works)
    assert steps.started == [20]


def test_another_step_finishes_its_file(open_window):  # noqa: F811
    win, begun, go = open_window(q={"calliopy": "Close calliopy"}, threaded=True), threading.Event(), threading.Event()

    def save():
        with changing():
            begun.set()
            go.wait(20)

    win.wait()
    win.run_job("Save", save)
    begun.wait(20)
    assert not win.close()
    win.drain()
    assert win.exists() and not win.close()
    go.set()
    wait_for(lambda: win.drain() or not win.exists())


def test_speed_is_kept_for_the_next_time(open_window, monkeypatch, site):  # noqa: F811
    with raw_data_open():
        (site.raw_data_dir / "usera" / "AA_1" / "S1-T30_ch525.bin").write_bytes(b"0" * 5000)
    assert site.raw_bytes([30])[30] >= 5000

    def calc(site, ids, **kw):
        path = site.adata_path(ids[0])
        t = path.stat().st_mtime + 10
        os.utime(path, (t, t))
        return [ExpResult(ids[0], ("calc_act",), path, None)]

    monkeypatch.setattr(kpkg, "calc_act", calc, raising=False)
    win = open_window()
    choose(win, exp=30)
    win.on_calc_act()
    assert win.jobs.speeds["activity"] > 0
    assert open_window().jobs.speeds["activity"] == pytest.approx(win.jobs.speeds["activity"])


def test_a_job_that_is_done_as_a_whole():
    called = []

    def run(exp_id):
        called.append(exp_id)
        report(0.5)
        if job.title == "stopped":
            jobs.remove(job)
            report(0.6)
        return [ExpResult(exp_id, (), None, None)]

    jobs = JobList(lambda job: None, threaded=False)
    job = Job("A", "merged dataset", [1, 2, 3], run, sizes=lambda ids: {ids[0]: 100}, whole=True)
    jobs.add(job)
    assert called == [1] and job.state == "done" and job.n_done == 3 and "merged dataset" in jobs.speeds
    job = Job("stopped", "merged dataset", [1, 2, 3], run, whole=True)
    jobs.add(job)
    assert job.state == "stopped" and job.results == [] and job.n_done == 0
    waiting = Job("B", "merged dataset", [1, 2], run, whole=True, size_of={1: 100})
    jobs.jobs.append(waiting)
    assert waiting.left == [1, 2] and jobs.time_left(waiting) == pytest.approx(100 * jobs.speeds["merged dataset"])
    assert jobs.held([2]) == {2: "B"} and jobs.held([2], besides="merged dataset") == {}


@pytest.mark.parametrize("ending", ["says how far it is", "ends", "fails"])
def test_a_whole_job_is_stopped_in_the_middle_of_a_step(ending, monkeypatch):
    began, go, ended, after = threading.Event(), threading.Event(), [], Steps()

    def run(exp_id):
        report(0.3)
        began.set()
        assert go.wait(20)
        if ending == "says how far it is":
            report(0.4)
        if ending == "fails":
            raise OSError("no file")
        return [ExpResult(exp_id, (), None, None)]

    monkeypatch.setattr("calliopy.app._jobs.STILL", -1)
    jobs = JobList(ended.append)
    job, other = Job("A", "merged dataset", [1, 2], run, whole=True), Job("B", "b", [1], after)
    jobs.add(job)
    wait_for(began.is_set)
    assert jobs.late(job)
    jobs.add(other)
    jobs.remove(job)
    assert job.state == "stopped" and job.ended and ended == [job] and not jobs.late(job)
    assert jobs.active() == [other] and not after.started and jobs.held([2]) == {2: "A (is stopping)"}
    go.set()
    wait_for(lambda: after.started)  # only now may another job change the files
    assert jobs.held([2]) == {}
    after.go.release()
    wait_for(lambda: not jobs.works)
    assert ended == [job, other] and job.results == [] and job.n_done == 0 and other.state == "done"


def test_a_job_that_stops_after_this_experiment_is_not_called_late(open_window, steps, monkeypatch):  # noqa: F811
    win = open_window(q={"Register data": "Only this animal (6)"}, threaded=True)
    choose(win, exp=30)
    win.on_register()
    wait_for(lambda: win.drain() or steps.started == [20])
    monkeypatch.setattr("calliopy.app._jobs.STILL", -1)
    job = win.jobs.active()[0]
    job.is_at(0.3)
    assert win._job_line(job)[1] == ("no progress", "warning")
    win.jobs.remove(job)
    assert win._job_line(job)[1] == ("30 %, stops after this one", "active") and win.jobs.time_left(job) is None
    steps.go.release()
    win.wait()
    assert job.state == "stopped"


def test_a_whole_job_that_saves_is_not_stopped():
    def run(exp_id):
        report(LAST_STOP)
        jobs.remove(job)
        report(0.99)
        return [ExpResult(exp_id, (), None, None)]

    jobs, job = JobList(lambda job: None, threaded=False), Job("A", "merged dataset", [1, 2], run, whole=True)
    jobs.add(job)
    assert job.state == "done" and job.n_done == 2


def test_a_whole_job_that_saves_makes_progress(open_window, monkeypatch):  # noqa: F811
    win = open_window(threaded=True)
    saving, go = threading.Event(), threading.Event()

    def make():
        report(0.95)
        with changing():
            saving.set()
            assert go.wait(20)

    win.add_merging("Merged dataset", "PRA", [20], make, lambda error: None)
    wait_for(saving.is_set)
    monkeypatch.setattr("calliopy.app._jobs.STILL", -1)
    job = win.jobs.active()[0]
    assert win.jobs.late(job) == "" and win._job_line(job)[1] == ("saving", "active")
    go.set()
    win.wait()
    assert job.state == "done"
