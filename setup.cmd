@echo off
setlocal
cd /d "%~dp0"

where py.exe >nul 2>&1
if not errorlevel 1 (
    py -3.13 --version >nul 2>&1
    if not errorlevel 1 goto create_env
)

where python.exe >nul 2>&1
if not errorlevel 1 (
    python -c "import sys; raise SystemExit(0 if sys.version_info[:2] == (3,13) else 1)" >nul 2>&1
    if not errorlevel 1 goto use_python
)

echo Python 3.13 was not found. Install Python 3.13, then run setup.cmd again.
pause
exit /b 1

:create_env
py -3.13 -m venv .venv
if errorlevel 1 goto fail
call .venv\Scripts\activate.bat
goto install

:use_python
python -m venv .venv
if errorlevel 1 goto fail
call .venv\Scripts\activate.bat

:install
python -m pip install --upgrade pip
if errorlevel 1 goto fail
python -m pip install -r requirements.txt
if errorlevel 1 goto fail

echo Setup complete. Run run.cmd to start MatchMoment.
pause
exit /b 0

:fail
echo Setup failed. Check Python 3.13 and your internet connection.
pause
exit /b 1
