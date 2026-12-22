@echo off
rem First-time setup: Python environment, libraries and AI models (about 4 GB of downloads).
cd /d "%~dp0"
where uv >nul 2>nul || (
  echo This setup needs "uv". Install it from https://docs.astral.sh/uv/ and run setup.bat again.
  pause & exit /b 1
)
if not exist .venv uv venv --python 3.12 .venv || goto failed
uv pip install --python .venv -r requirements.txt -r requirements-train.txt --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match || goto failed
rem EasyOCR also installs a version of OpenCV without windows; keep only the full one.
uv pip uninstall --python .venv opencv-python-headless opencv-python
for /f %%v in ('findstr /b opencv-python requirements.txt') do uv pip install --python .venv %%v || goto failed
.venv\Scripts\python.exe scripts\download_models.py || goto failed
if not exist models\banknote_head.npz .venv\Scripts\python.exe scripts\train_currency.py || goto failed
echo.
echo Setup finished. Double-click "Start Dashboard.bat" or "Start Voice Assistant.bat".
pause
exit /b 0
:failed
echo.
echo Setup did not finish. Read the message above, then run setup.bat again.
pause
exit /b 1
