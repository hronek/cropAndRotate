@echo off
setlocal EnableExtensions EnableDelayedExpansion

REM Ensures Python dependencies are installed. Uses --user install to avoid admin rights.

set "SCRIPT_DIR=%~dp0"
if not exist "%SCRIPT_DIR%config.bat" (
  echo Missing config.bat next to this script: "%SCRIPT_DIR%config.bat"
  exit /b 2
)
call "%SCRIPT_DIR%config.bat"

set "PY=%PYTHON_EXE%"
if exist "%PY%\" set "PY=%PY%python.exe"

if not exist "%PY%" (
  echo PYTHON_EXE not found: "%PY%"
  exit /b 2
)

if not exist "%SCRIPT_DIR%requirements.txt" (
  echo Missing requirements.txt: "%SCRIPT_DIR%requirements.txt"
  exit /b 2
)

REM Quick import check first (fast path).
"%PY%" -c "import cv2, numpy, PIL" >nul 2>&1
if %ERRORLEVEL%==0 (
  exit /b 0
)

echo Installing Python dependencies (this may take a while)...

REM Make sure pip exists.
"%PY%" -m pip --version >nul 2>&1
if not %ERRORLEVEL%==0 (
  echo pip not found, trying ensurepip...
  "%PY%" -m ensurepip --upgrade
  if not %ERRORLEVEL%==0 (
    echo Failed to bootstrap pip.
    exit /b 2
  )
)

REM Upgrade pip tooling (best effort).
"%PY%" -m pip install --user --upgrade pip setuptools wheel >nul 2>&1

REM Install deps.
"%PY%" -m pip install --user -r "%SCRIPT_DIR%requirements.txt"
if not %ERRORLEVEL%==0 (
  echo Failed to install dependencies. If this PC has no internet access, install them manually.
  exit /b 2
)

REM Verify.
"%PY%" -c "import cv2, numpy, PIL" >nul 2>&1
if not %ERRORLEVEL%==0 (
  echo Dependencies still not importable after install.
  exit /b 2
)

exit /b 0
