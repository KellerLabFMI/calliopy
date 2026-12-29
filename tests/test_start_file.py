"""``calliopy.bat``, the file to double-click in the clone."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

BAT = Path(__file__).parents[1] / "calliopy.bat"
pytestmark = pytest.mark.skipif(sys.platform != "win32" or not BAT.is_file(), reason="only on Windows, from a clone")


@pytest.fixture
def clone(tmp_path):
    folder = tmp_path / "a folder (1)" / "calliopy"
    folder.mkdir(parents=True)
    shutil.copy(BAT, folder)
    programs = tmp_path / "programs"
    programs.mkdir()
    (programs / "uv.cmd").write_text("@echo UV %*\n@exit /b %UV_CODE%\n")
    return folder


def start(clone, *given, code=0):
    env = {**os.environ, "UV_CODE": str(code), "PATH": f"{clone.parents[1] / 'programs'};{os.environ['PATH']}"}
    done = subprocess.run([str(clone / "calliopy.bat"), *given], cwd=clone.parent, env=env, stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=60, check=False)
    return done.returncode, done.stdout


def test_clone_alone(clone):
    code, said = start(clone, "--theme", "dark")
    assert code == 0 and "-m calliopy --theme dark" in said and str(clone) in said
    assert start(clone, code=3)[0] == 1


def test_shared_installation(clone):
    shared = clone.parent / ".calliopy"
    shared.mkdir()
    code, said = start(clone)
    assert code == 1 and "start.cmd is missing" in said and "UV" not in said
    # as when it pulls: the file itself is another one afterwards
    (shared / "start.cmd").write_text(f'@echo SHARED %*\n@(for /l %%i in (1,1,99) do @echo @echo CHANGED) > "{clone / "calliopy.bat"}"\n')
    said = start(clone, "--no-update")[1]
    assert "SHARED --no-update" in said and "UV" not in said and "CHANGED" not in said
