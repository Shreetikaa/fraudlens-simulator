@echo off
REM Double-click this file to start the FraudLens (Windows).
cd /d "%~dp0"
echo ============================================
echo    FraudLens: starting up
echo ============================================
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
.venv\Scripts\python -c "import streamlit, pandas, pyarrow, altair, sklearn" >nul 2>nul
if errorlevel 1 (
  echo.
  echo First run: setting things up ^(about 1-2 minutes, only once^)...
  if not exist ".venv\Scripts\python.exe" %PY% -m venv .venv || (echo Python is not installed. Get it from https://www.python.org/downloads/ & pause & exit /b 1)
  .venv\Scripts\python -m pip install --upgrade pip -q
  .venv\Scripts\python -m pip install -q -r app\requirements.txt || (echo Setup failed. Check your internet, delete the .venv folder and try again. & pause & exit /b 1)
)
echo.
echo Opening the FraudLens in your web browser... Keep this window open while you use it.
.venv\Scripts\python -m streamlit run app\app.py --server.headless false --browser.gatherUsageStats false
pause
