@echo off
setlocal enabledelayedexpansion

REM Ensure working directory is the repository root
cd /d "%~dp0"

echo ==================================================================
echo       MediAssist AI: Safety-Aware Bilingual Healthcare Triage      
echo ==================================================================

REM 1. Check Ollama Status
echo [1/3] Checking Ollama status...
where ollama >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    echo [OK] Ollama found in system PATH.
    
    REM Check if Ollama server is already running on port 11434
    curl -s http://localhost:11434/api/tags >nul 2>&1
    if !ERRORLEVEL! NEQ 0 (
        echo [INFO] Starting Ollama server in background...
        start "" /B ollama serve
        timeout /t 3 /nobreak >nul
    )

    echo Checking for qwen2.5:7b model...
    ollama list | findstr "qwen2.5:7b" >nul 2>&1
    if !ERRORLEVEL! NEQ 0 (
        echo [INFO] Pulling qwen2.5:7b model [approx 4.7GB]...
        ollama pull qwen2.5:7b
    ) else (
        echo [OK] Model qwen2.5:7b is ready.
    )
) else (
    echo [WARNING] Ollama is not installed or not in PATH.
    echo Install from https://ollama.ai for local Qwen 2.5 7B acceleration.
)

REM 2. Check Docker vs Native Execution
echo.
echo [2/3] Checking Docker status...
docker info >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    echo [OK] Docker daemon is running.
    echo.
    echo [3/3] Starting MediAssist via Docker Compose...
    echo       FastAPI Clinical API:  http://localhost:8000
    echo       WhatsApp-style Web UI: http://localhost:3000
    echo ==================================================================
    docker compose up --build
) else (
    echo [INFO] Docker daemon is not active. Running native servers.
    echo.
    echo [3/3] Starting FastAPI Backend and Next.js WhatsApp Web UI...
    echo       FastAPI Backend:  http://localhost:8000
    echo       WhatsApp Web UI:  http://localhost:3000
    echo ==================================================================
    start "MediAssist Backend" cmd /k "python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000"
    timeout /t 2 /nobreak >nul
    start "MediAssist Web UI" cmd /k "cd /d "%~dp0web" && npm run dev"
)

pause
