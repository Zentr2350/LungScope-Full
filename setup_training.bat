@echo off
setlocal
cd /d "%~dp0"
py -3.11 -m venv .venv-train
if errorlevel 1 goto failed
".venv-train\Scripts\python.exe" -m pip install -r requirements-training.txt
if errorlevel 1 goto failed
echo Training environment is ready.
exit /b 0
:failed
echo Setup failed. See the error above.
pause
exit /b 1
