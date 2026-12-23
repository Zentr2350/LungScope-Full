@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv-train\Scripts\python.exe" (
  echo Run setup_training.bat first.
  pause
  exit /b 1
)
if not exist "data\processed\metadata.json" (
  if not exist "data\raw\covidqu-v7.zip" (
    ".venv-train\Scripts\python.exe" -m training.download_data
    if errorlevel 1 exit /b 1
  )
  ".venv-train\Scripts\python.exe" -m training.prepare
  if errorlevel 1 exit /b 1
)
".venv-train\Scripts\python.exe" -m training.run_all --device cuda
if errorlevel 1 exit /b 1
".venv-train\Scripts\python.exe" -m training.promote
if errorlevel 1 exit /b 1
echo Completed. See experiments and models\active.json.
pause
