@echo off
title Voice Dictation
echo ========================================
echo   Voice Dictation - Starting...
echo   Hotkey: Ctrl+Shift+A (toggle on/off)
echo ========================================
echo.

cd /d "%~dp0"

:: Activate venv if exists
if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
)

python main.py

pause
