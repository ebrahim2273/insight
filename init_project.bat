@echo off
setlocal enableextensions enabledelayedexpansion

:: InSight Project Initializer (Windows)
:: Usage:
::   init_project.bat              -> setup only
::   init_project.bat --start      -> setup then start server
::   init_project.bat --enhanced   -> install enhanced requirements
::   init_project.bat --enhanced --start -> enhanced + start server

:: Always work from the script directory
cd /d "%~dp0"
echo ==============================================
echo   InSight Project Initializer (Windows)
echo ==============================================

:: Check Python availability
where python >nul 2>&1
if errorlevel 1 (
  echo [ERROR] Python is not installed or not on PATH.
  echo         Install Python 3.10+ from https://www.python.org/downloads/
  echo         and ensure "Add Python to PATH" is checked.
  exit /b 1
)

:: Create virtual environment if missing
if not exist "venv\Scripts\python.exe" (
  echo [INFO] Creating virtual environment...
  python -m venv venv
  if errorlevel 1 (
    echo [ERROR] Failed to create virtual environment.
    exit /b 1
  )
)

:: Activate virtual environment
call "venv\Scripts\activate.bat"
if errorlevel 1 (
  echo [ERROR] Failed to activate virtual environment.
  exit /b 1
)

:: Upgrade pip
echo [INFO] Upgrading pip...
python -m pip install --upgrade pip

:: Select requirements file
set REQ=requirements.txt
for %%A in (%*) do (
  if /I "%%~A"=="--enhanced" set REQ=requirements_enhanced.txt
)
if not exist "%REQ%" (
  echo [WARN] %REQ% not found. Falling back to requirements.txt
  set REQ=requirements.txt
)

:: Install dependencies
echo [INFO] Installing dependencies from %REQ% ...
pip install -r "%REQ%"
if errorlevel 1 (
  echo [ERROR] Dependency installation failed.
  echo         Check your internet connection or try again.
  exit /b 1
)

:: Ensure required directories exist
for %%D in ("student_data" "student_data\photos" "student_data\profiles" "face_data" "logs") do (
  if not exist "%%~D" (
    mkdir "%%~D"
    echo [INFO] Created directory %%~D
  )
)

:: Verify face model files (download if missing)
set MODELS_DIR=models
set MODEL_A=%MODELS_DIR%\res10_300x300_ssd_iter_140000.caffemodel
set MODEL_B=%MODELS_DIR%\res10_300x300_ssd_iter_140000_fp16.caffemodel
set MODEL_P=%MODELS_DIR%\deploy.prototxt
if not exist "%MODELS_DIR%" mkdir "%MODELS_DIR%"

set NEED_DL=0
for %%F in ("%MODEL_A%" "%MODEL_B%" "%MODEL_P%") do (
  if not exist "%%~F" set NEED_DL=1
)

if "%NEED_DL%"=="1" (
  echo [INFO] Missing model files; attempting download...
  powershell -NoProfile -ExecutionPolicy Bypass -Command ^
    "$ErrorActionPreference='Stop';" ^
    "$modelsDir = Join-Path (Get-Location) 'models'; New-Item -ItemType Directory -Force -Path $modelsDir | Out-Null;" ^
    "Invoke-WebRequest -Uri 'https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt' -OutFile (Join-Path $modelsDir 'deploy.prototxt');" ^
    "Invoke-WebRequest -Uri 'https://raw.githubusercontent.com/opencv/opencv_3rdparty/master/dnn/face_detector/res10_300x300_ssd_iter_140000.caffemodel' -OutFile (Join-Path $modelsDir 'res10_300x300_ssd_iter_140000.caffemodel')"
  if errorlevel 1 (
    echo [WARN] Automatic model download failed. Place required files into '%MODELS_DIR%' manually.
  ) else (
    echo [INFO] Model files downloaded.
  )
)

:: Optional: run schema check (non-fatal)
if exist "check_schema.py" (
  echo [INFO] Running schema check...
  python check_schema.py
)

:: Create default app_settings.json if missing
if not exist "app_settings.json" (
  echo [INFO] Creating default app_settings.json
  > app_settings.json echo { "debug": true, "host": "127.0.0.1", "port": 5000 }
)

echo.
echo [SUCCESS] Initialization complete.
echo.
for %%A in (%*) do (
  if /I "%%~A"=="--start" (
    echo [INFO] Starting development server...
    python app_basic.py
    goto :eof
  )
)

echo To start the server manually:
echo   1) call venv\Scripts\activate.bat
echo   2) python app_basic.py

endlocal
exit /b 0