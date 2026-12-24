@echo off
setlocal
cd /d "%~dp0"
python "%~dp0registration_ui.py"
if errorlevel 1 pause
endlocal
