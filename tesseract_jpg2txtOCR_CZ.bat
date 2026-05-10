set tesseract="c:\Program Files\Tesseract-OCR\tesseract.exe"
for %%f in (*.jpg) do %tesseract% "%%f" "%%~nf" -l ces