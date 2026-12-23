@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto missing
".venv\Scripts\python.exe" -m pip install --no-cache-dir --force-reinstall "PyQt5>=5.15.10,<5.16" PyQt5-Qt5 PyQt5-sip
if errorlevel 1 goto failed
echo Qt repaired. Run start.bat.
pause
exit /b 0
:missing
echo Run setup.bat on THIS computer first. Do not copy .venv between computers.
pause
exit /b 1
:failed
echo Repair failed. Check internet access and pip messages above.
pause
exit /b 1
