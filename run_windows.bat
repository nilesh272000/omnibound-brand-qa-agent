@echo off
setlocal EnableDelayedExpansion
REM Double-click to start the Brand Q&A Agent on Windows (no Docker needed).
REM First run: creates .venv and installs packages (takes a few minutes).
cd /d "%~dp0"

if not exist ".env" (
  copy ".env.example" ".env" >nul
  echo.
  echo  A new .env file was created. Paste your OPENAI_API_KEY and PINECONE_API_KEY,
  echo  save the file, close Notepad, then run this script again.
  echo.
  notepad ".env"
  pause
  exit /b 1
)

if exist ".venv\Scripts\python.exe" goto start

REM ---- find Python 3.11+ (py launcher first, then python on PATH) ----
set "PY="
for %%V in (3.12 3.13 3.11 3.14) do (
  if not defined PY (
    py -%%V -c "import sys" >nul 2>nul && set "PY=py -%%V"
  )
)
if not defined PY (
  python -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo.
  echo  Python 3.11 or newer was not found.
  echo  Install Python 3.12 from https://www.python.org/downloads/  ^(tick "Add python.exe to PATH"^)
  echo  then run this script again.
  echo.
  pause
  exit /b 1
)

echo Using: !PY!
echo Creating virtual environment...
!PY! -m venv .venv
if errorlevel 1 ( pause & exit /b 1 )
echo Installing packages ^(first run only, a few minutes^)...
".venv\Scripts\python.exe" -m pip install --upgrade pip -q
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
  echo.
  echo  Package installation failed. Check your internet/proxy, delete the .venv folder,
  echo  and run this script again.
  rmdir /s /q .venv
  pause
  exit /b 1
)

:start
echo.
echo  Starting on http://localhost:8000   ^(API docs: http://localhost:8000/docs^)
echo  The first start also creates the Pinecone index, which can take about a minute.
echo  The browser opens in ~12 s. If the page is blank, wait a moment and refresh.
echo  Press Ctrl+C to stop.
echo.
REM open the browser once the server has had time to start
start "" /min cmd /c "timeout /t 12 >nul & start http://localhost:8000/docs"
".venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
pause
