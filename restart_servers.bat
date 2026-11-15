@echo off
title MediAssist AI Server Manager

echo =========================================
echo Restarting MediAssist AI Servers...
echo =========================================

echo.
echo Stopping FastAPI backend (Port 8000)...
for /f "tokens=5" %%a in ('netstat -a -n -o ^| findstr :8000') do (
    if %%a neq 0 taskkill /F /PID %%a 2>nul
)

echo Stopping Next.js frontend (Port 3000)...
for /f "tokens=5" %%a in ('netstat -a -n -o ^| findstr :3000') do (
    if %%a neq 0 taskkill /F /PID %%a 2>nul
)

echo.
echo Starting FastAPI Backend...
start "MediAssist Backend" cmd /k "cd /d "%~dp0" && python -m uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000"

timeout /t 3 /nobreak >nul

echo Starting Next.js WhatsApp Web UI...
start "MediAssist Web UI" cmd /k "cd /d "%~dp0web" && npm run dev"

echo.
echo =========================================
echo Servers successfully restarted!
echo FastAPI Backend: http://localhost:8000
echo Next.js Web UI:  http://localhost:3000
echo =========================================
