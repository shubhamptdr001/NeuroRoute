@echo off
setlocal
title NeuroRoute - Adaptive AI Inference
cd /d "%~dp0"

echo ==================================================
echo             NEUROROUTE LAUNCHER
echo ==================================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [1/4] Creating Python virtual environment...
    py -3 -m venv .venv >nul 2>&1
    if errorlevel 1 (
        python -m venv .venv
        if errorlevel 1 (
            echo ERROR: Python 3 was not found. Install Python 3.10-3.12 and retry.
            pause
            exit /b 1
        )
    )
)

echo [2/4] Checking required packages...
"%~dp0.venv\Scripts\python.exe" -c "import fastapi, uvicorn, streamlit, groq, dotenv, pypdf, pandas, requests, PIL, faiss, sentence_transformers" >nul 2>&1
if errorlevel 1 (
    echo Installing required packages from requirements.txt...
    "%~dp0.venv\Scripts\python.exe" -m pip install --upgrade pip
    "%~dp0.venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo ERROR: Package installation failed. Check your internet connection.
        pause
        exit /b 1
    )
)

if not exist ".env" (
    if exist ".env.example" (
        copy ".env.example" ".env" >nul
        echo [INFO] Created .env. Add your Groq API key there for live model responses.
    )
)

echo [3/4] Stopping any stale backend/frontend processes and starting FastAPI backend...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr /C:":8000 " ^| findstr /C:"LISTENING"') do (
    if not "%%a"=="0" (
        echo Stopping existing process on port 8000 - PID %%a...
        taskkill /F /PID %%a >nul 2>&1
    )
)
for /f "tokens=5" %%a in ('netstat -aon ^| findstr /C:":8501 " ^| findstr /C:"LISTENING"') do (
    if not "%%a"=="0" (
        echo Stopping existing process on port 8501 - PID %%a...
        taskkill /F /PID %%a >nul 2>&1
    )
)
ping -n 2 127.0.0.1 >nul

start "NeuroRoute API" /min "%~dp0.venv\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

echo Waiting for backend...
"%~dp0.venv\Scripts\python.exe" scripts\wait_for_api.py
if errorlevel 1 (
    echo ERROR: Backend did not start. Check the NeuroRoute API window or port 8000.
    pause
    exit /b 1
)

echo [4/4] Starting Streamlit frontend...
echo Browser will open at http://localhost:8501
"%~dp0.venv\Scripts\python.exe" -m streamlit run frontend\app.py --server.port 8501
echo.
echo NeuroRoute stopped.
pause
