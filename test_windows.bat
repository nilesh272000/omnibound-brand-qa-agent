@echo off
REM Double-click to run the test suite (no API keys or internet needed).
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run run_windows.bat once first to install the packages.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m pytest -v
pause
