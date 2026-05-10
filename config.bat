@echo off
REM User configuration for batch processing.
REM Adjust paths/values as needed.

REM Path to Python (either folder like C:\Python311\ OR full path to python.exe)
set "PYTHON_EXE=C:\Python311\"

REM Path to Tesseract (either folder like C:\Program Files\Tesseract-OCR\ OR full path to tesseract.exe)
set "TESSERACT_EXE=C:\Program Files\Tesseract-OCR\"

REM Folder containing tessdata (must include osd.traineddata and language traineddata, e.g. ces.traineddata)
set "TESSDATA_PREFIX=C:\Program Files\Tesseract-OCR\tessdata"

REM OCR language used for fallback scoring (when OSD confidence is low)
set "OCR_LANG=ces"

REM Run OCR after processing (0/1). Creates .txt next to each output image.
set "RUN_OCR=1"

REM Output format: jpg or png
set "OUTPUT_FORMAT=jpg"

REM Output mode:
REM - direct       => output\<relative_path_from_input>\file.jpg
REM - include-root => output\<input_folder_name>\<relative_path_from_input>\file.jpg
set "OUTPUT_MODE=direct"

REM JPG quality (1-100)
set "JPEG_QUALITY=85"

REM OSD confidence threshold. If below, fallback tries 0/90/180/270 via OCR scoring.
REM Higher = safer but slower. Start with 5 and adjust if needed.
set "OSD_MIN_CONF=5"

REM Rotation strategy: hybrid | fallback_only | osd_only
REM - hybrid: use OSD when confident, otherwise OCR fallback (recommended)
REM - fallback_only: always try 0/90/180/270 (slowest, often most robust)
REM - osd_only: only OSD (fast, less robust)
set "ROTATE_STRATEGY=hybrid"

REM Max dimension (pixels) for OSD / OCR preview images (speeds up tesseract)
set "OSD_MAX_SIZE=1400"
set "OCR_MAX_SIZE=1200"

REM Max dimension (pixels) for document edge detection (crop/deskew)
set "DETECT_MAX_SIZE=1600"

REM Reject crops that are too small compared to the image (prevents cropping just one article).
REM 0.30 means at least 30% of image area must remain after crop.
set "MIN_CROP_AREA_RATIO=0.30"

REM Crop method: auto | edges | brightness
set "CROP_METHOD=auto"

REM Perspective warp (0/1). If 1, tries to remove corner background tightly and make a "scan".
REM If you want strictly "no perspective change", keep this at 0.
set "WARP=0"

REM Extra crop expansion (fraction of detected page size). Helps avoid cutting corners if detection is imperfect.
set "CROP_EXPAND=0.02"

REM Crop padding (pixels and pct of image max-dim). Also helps avoid cutting corners.
set "PADDING_PX=18"
set "PADDING_PCT=0.012"

REM Create output/_review/index.html with thumbnails to give feedback quickly (0/1)
set "REVIEW=0"

REM Skip if output file already exists (0/1)
set "SKIP_EXISTING=1"

REM Auto-install Python dependencies on first run (0/1)
set "AUTO_INSTALL_DEPS=1"
