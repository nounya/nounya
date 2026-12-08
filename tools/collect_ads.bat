@echo off
rem Collect Algerian video ads from the Meta Ad Library and keep only their audio.
cd /d "%~dp0.."
if not exist .venv (
  py -3 -m venv .venv || goto :error
  .venv\Scripts\python -m pip install -e ".[collect]" || goto :error
  .venv\Scripts\python -m playwright install chromium || goto :error
)
.venv\Scripts\python -m data_collection collect --target 5000 %*
.venv\Scripts\python -m data_collection export
pause
exit /b
:error
echo Setup failed. Check that Python 3.10+ is installed.
pause
