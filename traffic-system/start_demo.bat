@echo off
rem ============================================================
rem  Smart Traffic Light FYP - one-click jury demo
rem  Double-click this file. It opens:
rem    1. the dashboard in your browser (window "Dashboard")
rem    2. SUMO-GUI with the morning rush hour (window "Simulation")
rem  Optional: start_demo.bat adaptive   (or fixed / actuated / ml)
rem  To stop: close the SUMO window, and the two black windows.
rem ============================================================
title Smart Traffic Light - demo launcher
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo The Python environment .venv was not found in this folder.
    echo Run:  python -m venv .venv   and   .venv\Scripts\python.exe -m pip install -r requirements.txt
    pause
    exit /b 1
)

echo Checking MongoDB...
".venv\Scripts\python.exe" -c "from pymongo import MongoClient; MongoClient('mongodb://localhost:27017', serverSelectionTimeoutMS=3000).admin.command('ping')" >nul 2>nul
if errorlevel 1 (
    echo.
    echo MongoDB is not running. Start the MongoDB service (or open Compass^), then run this file again.
    pause
    exit /b 1
)

set "CONTROLLER=%~1"
if "%CONTROLLER%"=="" set "CONTROLLER=ml"

echo Starting the dashboard...
start "Dashboard" cmd /k ".venv\Scripts\python.exe -m streamlit run dashboard\app.py"

echo Waiting for the dashboard to open...
timeout /t 8 /nobreak >nul

echo Starting SUMO (controller: %CONTROLLER%)...
start "Simulation" cmd /k ".venv\Scripts\python.exe scripts\run_live_demo.py --controller %CONTROLLER% --start-hour 7 --delay 150"

echo.
echo Demo started. The dashboard's "Live intersection" tab follows the simulation by itself.
timeout /t 6 >nul
