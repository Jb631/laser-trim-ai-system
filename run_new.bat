@echo off
REM Laser Trim Analyzer -- Windows launcher (work machine). The ONE launcher since 2026-12-17:
REM the old run_v6.bat and run_v5.bat are gone (James: "i dont want 2 or 3 apps living inside
REM each other"). No hardcoded paths: runs from wherever this folder lives.
REM First run: creates .venv and installs the pinned libraries. Needs Python 3.12 or newer on
REM PATH: the pinned numpy 2.5.2 and scipy 1.18.1 require 3.12. Tested 2026-09-26: the whole test
REM gate on 3.14 with this pinned set. Needs one-time internet/proxy access for pip.
REM scripts\build_exe.ps1 (the coworker's .exe) builds from the .venv this makes.
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo First run: creating virtual environment...
    python -m venv .venv || goto :err
    echo Installing dependencies ^(one time, a few minutes^)...
    .venv\Scripts\python -m pip install --upgrade pip
    REM Pinned = the exact library versions proven on the home machine.
    .venv\Scripts\python -m pip install -r requirements-pinned.txt || goto :err
    .venv\Scripts\python -m pip install -e . --no-deps || goto :err
)

REM The new screens need PySide6 (Qt for Python). A .venv made before 2026-12-16 does not have
REM it: install the pinned version once. Nothing else in the .venv is touched.
.venv\Scripts\python -c "import PySide6" 2>nul
if errorlevel 1 (
    echo One time: installing the new screens' library ^(PySide6, about 85 MB^)...
    .venv\Scripts\python -m pip install PySide6-Essentials==6.12.1 shiboken6==6.12.1 || goto :err
)

echo Starting Laser Trim Analyzer...
.venv\Scripts\python -m src
if errorlevel 1 goto :err
exit /b 0

:err
echo.
echo Something went wrong - read the message above. The app also logs to
echo data\laser_trim.log inside this folder.
pause
