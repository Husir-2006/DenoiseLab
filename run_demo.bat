@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -m denoiselab.demo
) else (
  python -m denoiselab.demo
)
if errorlevel 1 pause
