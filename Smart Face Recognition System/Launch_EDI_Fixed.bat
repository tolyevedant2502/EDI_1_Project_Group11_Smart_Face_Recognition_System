@echo off
setlocal
cd /d "%~dp0"

set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
if exist "%PYTHON_EXE%" (
    "%PYTHON_EXE%" -c "import sys" >nul 2>&1
    if not errorlevel 1 goto run_app
)

set "PYTHON_EXE=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if exist "%PYTHON_EXE%" goto run_app

set "PYTHON_EXE=%ProgramFiles%\Python312\python.exe"
if exist "%PYTHON_EXE%" goto run_app

where py >nul 2>&1
if not errorlevel 1 goto run_with_py

echo Python 3.12 was not found. Install it from https://www.python.org/downloads/
pause
exit /b 1

:run_app
"%PYTHON_EXE%" "%~dp0Launch_EDI_Fixed.py"
exit /b %ERRORLEVEL%

:run_with_py
py -3.12 "%~dp0Launch_EDI_Fixed.py"
exit /b %ERRORLEVEL%
