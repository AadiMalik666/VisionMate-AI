@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (echo Run setup.bat first. & pause & exit /b 1)
echo Starting VisionMate for phones. A page with a code to scan opens by itself.
.venv\Scripts\python.exe phone.py
pause
