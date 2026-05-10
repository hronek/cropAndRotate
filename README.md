# CropAndRotate2 (Windows batch)

Batch processing for photos of newspapers/pages:

- **Auto-rotate by text** (Tesseract OSD + OCR fallback)
- **Tight crop** around the page/paper (auto contour detection + optional perspective warp)
- **EXIF orientation** is respected (phone photos)

## Quick start

1. Edit `config.bat` (paths to Python + Tesseract).
2. Run:
   - `process_newspapers.bat` (processes current folder recursively)
   - or `process_newspapers.bat "C:\path\to\photos"`

Outputs go to `.\output\...` and keep original base filenames.

## Notes

- By default (`AUTO_INSTALL_DEPS=1`), the first run auto-installs Python deps from `requirements.txt` via `pip --user`.
- If you set `REVIEW=1` in `config.bat`, it will also generate `output\_review\index.html` with input/output thumbnails (fast feedback loop).
- If you set `RUN_OCR=1`, it will create a `*.txt` file next to each output image using Tesseract (`OCR_LANG`).
- If cropping ever grabs only a small part of the page, increase `MIN_CROP_AREA_RATIO` in `config.bat` (more strict) so it falls back to “no crop” instead of a bad crop.
- If there is too much background around corners, you can enable `WARP=1` for a tighter “scan-like” result (changes perspective).
- Needs `tessdata\osd.traineddata` and your language traineddata (e.g. `ces.traineddata`).
- For large batches, if `OSD_MIN_CONF` is too high, more images will use the slower 4-rotation OCR fallback.
