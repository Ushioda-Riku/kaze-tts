@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONPATH=.
if "%~1"=="" (
    ".\.venv\Scripts\python.exe" synth.py --play
) else (
    ".\.venv\Scripts\python.exe" synth.py %*
)
