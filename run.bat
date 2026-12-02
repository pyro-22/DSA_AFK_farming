@echo off
cd /d "%~dp0"
if not exist venv (
    echo First run: creating virtual environment and installing requirements...
    python -m venv venv || (echo Python not found. Install Python 3.10+ and tick "Add to PATH". & pause & exit /b 1)
    venv\Scripts\python -m pip install --upgrade pip
    venv\Scripts\python -m pip install -r requirements.txt || (pause & exit /b 1)
)
venv\Scripts\python farm_v3_4.py %*
pause
