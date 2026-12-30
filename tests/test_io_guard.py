"""Ending a program while a thread changes a MAT-file."""

import threading

import pytest

from calliopy.io import delete_mat_variables, load_mat, save_h5, save_mat, update_mat
from calliopy.io._guard import WritingStoppedError, changing, is_writing, stop_writing


@pytest.mark.parametrize(("save", "ending"), [(save_mat, "mat"), (save_h5, "h5")])
def test_a_stopped_thread_begins_no_file(tmp_path, save, ending):
    path, go, seen = tmp_path / f"a.{ending}", threading.Event(), []
    save(path, {"a": 1.0, "b": 2.0})

    def work():
        go.wait(20)
        for write in (lambda: update_mat(path, {"a": 3.0}), lambda: delete_mat_variables(path, ["b"]),
                      lambda: save(path, {"c": 1.0}), lambda: save(tmp_path / f"new.{ending}", {"c": 1.0})):
            with pytest.raises(WritingStoppedError):
                write()
        seen.append(True)

    thread = threading.Thread(target=work)
    thread.start()
    stop_writing(thread)
    go.set()
    thread.join(20)
    assert seen and load_mat(path) == {"a": 1.0, "b": 2.0} and [p.name for p in tmp_path.iterdir()] == [f"a.{ending}"]
    update_mat(path, {"a": 4.0})  # other threads can
    assert load_mat(path)["a"] == 4.0


def test_a_file_that_was_begun_is_finished():
    begun, go, done = threading.Event(), threading.Event(), []

    def work():
        with changing():
            begun.set()
            go.wait(20)
            with changing():  # within the same change
                done.append(1)
        with pytest.raises(WritingStoppedError), changing():
            done.append(2)

    thread = threading.Thread(target=work)
    thread.start()
    begun.wait(20)
    stop_writing(thread)
    assert is_writing(thread) and not is_writing(threading.current_thread())
    go.set()
    thread.join(20)
    assert done == [1] and not is_writing(thread)
