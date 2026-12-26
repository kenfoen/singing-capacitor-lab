@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto install
where py >nul 2>&1
if not errorlevel 1 (
    py -3.12 -c "import sys" >nul 2>&1
    if not errorlevel 1 py -3.12 -m venv .venv
)
if not exist ".venv\Scripts\python.exe" python -m venv .venv
if not exist ".venv\Scripts\python.exe" goto error
:install
if exist ".venv\ready-v1" goto run
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto error
".venv\Scripts\python.exe" -c "import tkinter,numpy,scipy,sklearn,openpyxl" || goto error
echo ready > ".venv\ready-v1"
:run
if /i "%~1"=="test" (
    ".venv\Scripts\python.exe" -m unittest discover
    if errorlevel 1 goto error
    exit /b 0
)
if not exist "demo-4297Hz.wav" ".venv\Scripts\python.exe" demo.py
".venv\Scripts\python.exe" capacitor.py
if errorlevel 1 goto error
exit /b 0
:error
echo Check Python 3.12, Tk, Internet connection and write permissions.
pause
exit /b 1
