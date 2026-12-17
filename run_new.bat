@echo off
REM Laser Trim Analyzer -- the NEW screens (2026-12-16). Windows launcher (work machine).
REM Same folder, same .venv, same database and settings as run_v6.bat, which still starts the
REM classic screens. No hardcoded paths: runs from wherever this folder lives.
REM Needs Python 3.12 or newer on PATH for a first run (see run_v6.bat), and one-time
REM internet/proxy access for pip.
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

echo Starting Laser Trim Analyzer ^(new screens^)...
.venv\Scripts\python -m src --qt
if errorlevel 1 goto :err
exit /b 0

:err
echo.
echo Something went wrong - read the message above. The app also logs to
echo data\laser_trim.log inside this folder. run_v6.bat still starts the classic screens.
pause
