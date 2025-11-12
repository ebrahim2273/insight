@echo off
setlocal enabledelayedexpansion

REM ============================================================
REM InSight Setup & Run (Windows)
REM - Creates venv if missing
REM - Installs core dependencies
REM - Optionally installs enhanced deps if toolchain available
REM - Launches the website
REM ============================================================

REM Navigate to this script's directory; if parent has Insight, enter it
cd /d "%~dp0"
if exist "app_basic.py" (
  REM Already in Insight folder
) else if exist "Insight\app_basic.py" (
  cd "Insight"
) else (
  echo Could not locate the Insight app files. Place this script next to app_basic.py or Insight\app_basic.py.
  pause
  exit /b 1
)

set "VENV_PY=venv\Scripts\python.exe"
set "VENV_PIP=venv\Scripts\pip.exe"

echo.
echo ============================================================
echo  InSight Setup
echo ============================================================

REM Check Python availability
where /q py
if %ERRORLEVEL% EQU 0 (
  set "PY_CMD=py -3"
) else (
  where /q python
  if %ERRORLEVEL% EQU 0 (
    set "PY_CMD=python"
  ) else (
    echo Python 3 is not found in PATH.
    echo Install Python 3.8-3.11 from https://www.python.org/downloads/ and retry.
    pause
    exit /b 1
  )
)

echo Checking virtual environment...
if not exist "%VENV_PY%" (
  echo Creating virtual environment...
  %PY_CMD% -m venv venv
  if %ERRORLEVEL% NEQ 0 (
    echo Failed to create virtual environment.
    pause
    exit /b 1
  )
)

echo Upgrading pip...
"%VENV_PY%" -m pip install --upgrade pip

REM Install core dependencies explicitly (avoids dlib build issues)
echo Installing core dependencies...
"%VENV_PIP%" install Flask==2.3.3 opencv-python==4.8.1.78 numpy==1.24.3 Pillow==10.0.1 scikit-learn==1.3.0 scipy==1.11.3 reportlab==4.0.4
if %ERRORLEVEL% NEQ 0 (
  echo Core dependency installation encountered errors.
  echo Check internet connection and retry.
  pause
  exit /b 1
)

REM Try optional enhanced dependencies if CMake is present
echo Checking for CMake (optional enhanced features)...
where /q cmake
if %ERRORLEVEL% EQU 0 (
  echo CMake found. Attempting optional enhanced dependencies (dlib, face-recognition)...
  "%VENV_PIP%" install cmake==3.27.7 dlib==19.24.2 face-recognition==1.3.0
  if %ERRORLEVEL% NEQ 0 (
    echo Optional enhanced dependencies failed to install. Continuing in basic mode.
  ) else (
    echo Optional enhanced dependencies installed successfully.
  )
) else (
  echo CMake not found. Skipping optional enhanced dependencies. Basic mode will be used.
)

REM Report library availability
"%VENV_PIP%" show face-recognition >nul 2>&1
if %ERRORLEVEL% EQU 0 (
  set "FR_AVAILABLE=✓"
) else (
  set "FR_AVAILABLE=✗"
)

echo.
echo Face Recognition Libraries Available:
echo   - OpenCV: ✓
echo   - face_recognition (HOG): !FR_AVAILABLE!
echo   - OpenCV DNN (SSD): ✓
echo.

echo Starting InSight server...
start "InSight" http://127.0.0.1:5000/

REM Default to basic app for reliability; change to app_enhanced.py if desired
"%VENV_PY%" app_basic.py

endlocal