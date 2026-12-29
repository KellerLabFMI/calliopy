@rem Starts calliopy. If there is a folder .calliopy beside this clone, it belongs to a shared installation, and that one starts: README.md
@rem One line, because the start may pull a new version of this file while it runs.
@(if exist "%~dp0..\.calliopy\" (if exist "%~dp0..\.calliopy\start.cmd" (call "%~dp0..\.calliopy\start.cmd" %*) else (echo The shared installation in "%~dp0..\.calliopy" is not complete: start.cmd is missing. & pause & exit /b 1)) else (uv run --project "%~dp0." --all-extras --no-dev --locked python -m calliopy %* || (pause & exit /b 1))) & exit /b
