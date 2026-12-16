@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Run setup.cmd first.
  pause
  exit /b 1
)
call .venv\Scripts\activate.bat
set HOST=127.0.0.1
set PORT=5000
python app.py
pause
