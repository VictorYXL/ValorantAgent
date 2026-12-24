@echo off
setlocal
cd /d "%~dp0..\.."
if defined VA_PYTHON (
    "%VA_PYTHON%" -X utf8 scripts\agent\observer.py
) else if exist "..\.venv-gamescaling\Scripts\python.exe" (
    "..\.venv-gamescaling\Scripts\python.exe" -X utf8 scripts\agent\observer.py
) else (
    where uv >nul 2>&1
    if errorlevel 1 (
        python -X utf8 scripts\agent\observer.py
    ) else (
        uv run --locked --python 3.12 python -X utf8 scripts\agent\observer.py
    )
)
if errorlevel 1 pause
