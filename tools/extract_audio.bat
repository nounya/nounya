@echo off
rem Drag a folder of videos onto this file: the audio is written next to it in "<folder>_audio".
cd /d "%~dp0.."
if "%~1"=="" (
  echo Drag a folder of videos onto this file.
  pause
  exit /b
)
if not exist .venv (
  py -3 -m venv .venv
  .venv\Scripts\python -m pip install -e .
)
.venv\Scripts\python -m data_collection extract "%~1" --out "%~1_audio"
pause
