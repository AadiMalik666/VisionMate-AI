@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (echo Run setup.bat first. & pause & exit /b 1)
echo Starting VisionMate AI. The browser opens by itself; the first load takes about 30 seconds.
echo Close this window to stop the program.
.venv\Scripts\python.exe -m streamlit run app.py
pause
