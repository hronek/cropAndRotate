@echo off
setlocal EnableExtensions EnableDelayedExpansion

set "SCRIPT_DIR=%~dp0"
if not exist "%SCRIPT_DIR%config.bat" (
  echo Missing config.bat next to this script: "%SCRIPT_DIR%config.bat"
  exit /b 2
)

call "%SCRIPT_DIR%config.bat"

if "%AUTO_INSTALL_DEPS%"=="1" (
  call "%SCRIPT_DIR%ensure_deps.bat"
  if not "%ERRORLEVEL%"=="0" exit /b %ERRORLEVEL%
)

set "PY=%PYTHON_EXE%"
if exist "%PY%\" set "PY=%PY%python.exe"

set "TESS=%TESSERACT_EXE%"
if exist "%TESS%\" set "TESS=%TESS%tesseract.exe"

set "TESSDATA=%TESSDATA_PREFIX%"

if not exist "%PY%" (
  echo PYTHON_EXE not found: "%PY%"
  exit /b 2
)
if not exist "%TESS%" (
  echo TESSERACT_EXE not found: "%TESS%"
  exit /b 2
)
if not exist "%TESSDATA%" (
  echo TESSDATA_PREFIX not found: "%TESSDATA%"
  exit /b 2
)

set "INPUT_DIR=%~1"
if "%INPUT_DIR%"=="" set "INPUT_DIR=%cd%"

set "OUTPUT_DIR=%cd%\\output"

REM Ensure Tesseract can find tessdata
set "TESSDATA_PREFIX=%TESSDATA%"

echo Input : "%INPUT_DIR%"
echo Output: "%OUTPUT_DIR%"

set "EXTRA_ARGS="
if "%SKIP_EXISTING%"=="1" set "EXTRA_ARGS=%EXTRA_ARGS% --skip-existing"
if "%REVIEW%"=="1" set "EXTRA_ARGS=%EXTRA_ARGS% --review"
if "%WARP%"=="1" set "EXTRA_ARGS=%EXTRA_ARGS% --warp"
if "%RUN_OCR%"=="1" set "EXTRA_ARGS=%EXTRA_ARGS% --ocr"

"%PY%" "%SCRIPT_DIR%process_newspapers.py" ^
  --input "%INPUT_DIR%" ^
  --output "%OUTPUT_DIR%" ^
  --recursive ^
  --output-mode "%OUTPUT_MODE%" ^
  --format "%OUTPUT_FORMAT%" ^
  --jpeg-quality "%JPEG_QUALITY%" ^
  --tesseract "%TESS%" ^
  --tessdata "%TESSDATA%" ^
  --lang "%OCR_LANG%" ^
  --rotate-strategy "%ROTATE_STRATEGY%" ^
  --osd-min-conf "%OSD_MIN_CONF%" ^
  --osd-max-size "%OSD_MAX_SIZE%" ^
  --ocr-max-size "%OCR_MAX_SIZE%" ^
  --detect-max-size "%DETECT_MAX_SIZE%" ^
  --min-crop-area-ratio "%MIN_CROP_AREA_RATIO%" ^
  --crop-method "%CROP_METHOD%" ^
  --padding-px "%PADDING_PX%" ^
  --padding-pct "%PADDING_PCT%" ^
  --crop-expand "%CROP_EXPAND%" ^
  %EXTRA_ARGS%

set "EXITCODE=%ERRORLEVEL%"
echo Done (exit code %EXITCODE%).
exit /b %EXITCODE%
