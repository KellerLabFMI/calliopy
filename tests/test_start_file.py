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
    said = start(clone)[1]
    assert "start.cmd is missing" in said and "UV" not in said
    # As when it pulls: the file itself is another one afterwards
    (shared / "start.cmd").write_text(f'@echo SHARED %*\n@(for /l %%i in (1,1,99) do @echo @echo CHANGED) > "{clone / "calliopy.bat"}"\n')
    said = start(clone, "--no-update")[1]
    assert "SHARED --no-update" in said and "UV" not in said and "CHANGED" not in said


def powershell(command, link):
    return subprocess.run(["powershell", "-NoProfile", "-Command", "$s = (New-Object -ComObject WScript.Shell).CreateShortcut($env:LINK); " + command],
                          env={**os.environ, "LINK": str(link)}, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                          timeout=60, check=True).stdout.splitlines()


def look_at(link):
    return powershell("$s.TargetPath; $s.WorkingDirectory; $s.IconLocation", link)


def test_shortcut_with_the_icon(clone):
    """Made by the first start, also in a folder with a space and brackets; one that is there stays as it is."""
    said = start(clone)[1]
    link = clone / "calliopy.lnk"
    assert link.is_file() and "UV" in said
    told = look_at(link)
    assert Path(told[0]).samefile(clone / "calliopy.bat") and Path(told[1]).samefile(clone)
    assert told[2].endswith(r"calliopy\src\calliopy\wings.ico,0") and (BAT.parent / "src/calliopy/wings.ico").is_file()
    link.write_bytes(b"own")
    start(clone)
    assert link.read_bytes() == b"own"


def test_shortcut_with_the_symbol_from_before(clone):
    """Windows would go on showing the picture that it has kept for that file. So the shortcut is made again, once."""
    link = clone / "calliopy.lnk"
    powershell(f"$s.TargetPath = '{clone / 'calliopy.bat'}'; $s.IconLocation = '{clone / 'src/calliopy/calliopy.ico'}'; $s.Save()", link)
    assert "calliopy.ico" in look_at(link)[2]
    assert "UV" in start(clone)[1] and look_at(link)[2].endswith(r"calliopy\src\calliopy\wings.ico,0")
    made = link.stat().st_mtime_ns
    start(clone)
    assert link.stat().st_mtime_ns == made
