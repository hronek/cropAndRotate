from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from html import escape as html_escape
from pathlib import Path
from typing import Iterable, Optional

import cv2
import numpy as np

try:
    from PIL import Image, ImageOps
except Exception:  # pragma: no cover
    Image = None
    ImageOps = None


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class CropResult:
    image: np.ndarray
    ok: bool
    deskew_angle_deg: float
    area_ratio: float
    method: str


@dataclass
class OSDResult:
    rotate_deg: Optional[int]
    orient_conf: Optional[float]
    raw_text: str


@dataclass
class RotateResult:
    image: np.ndarray
    method: str  # "osd" | "fallback" | "none"
    osd_rotate_deg: Optional[int]
    osd_orient_conf: Optional[float]
    chosen_ccw_deg: int
    fallback_scores: Optional[dict[int, float]]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Batch crop + autorotate (by text) for newspaper photos.")
    p.add_argument("--input", required=True, help="Input directory (processed recursively if --recursive).")
    p.add_argument("--output", required=True, help="Output directory (created if needed).")
    p.add_argument("--recursive", action="store_true", help="Process subdirectories recursively.")
    p.add_argument(
        "--output-mode",
        choices=["direct", "include-root"],
        default="direct",
        help="Where to place outputs under --output.",
    )
    p.add_argument("--format", choices=["jpg", "png"], default="jpg", help="Output image format.")
    p.add_argument("--jpeg-quality", type=int, default=92, help="JPG quality 1-100.")

    p.add_argument("--tesseract", required=True, help="Full path to tesseract.exe.")
    p.add_argument("--tessdata", required=True, help="Path to tessdata directory.")
    p.add_argument("--lang", default="ces", help="Language for fallback OCR scoring (e.g., ces).")
    p.add_argument(
        "--rotate-strategy",
        choices=["hybrid", "fallback_only", "osd_only"],
        default="hybrid",
        help="Rotation strategy for 0/90/180/270 decision.",
    )
    p.add_argument("--osd-min-conf", type=float, default=5.0, help="OSD min confidence to trust directly.")

    p.add_argument("--osd-max-size", type=int, default=1400, help="Max dimension for OSD preview.")
    p.add_argument("--ocr-max-size", type=int, default=1200, help="Max dimension for OCR TSV scoring preview.")
    p.add_argument("--detect-max-size", type=int, default=1600, help="Max dimension for contour detection.")

    p.add_argument(
        "--crop-method",
        choices=["auto", "edges", "brightness"],
        default="auto",
        help="How to detect the page contour (auto tries multiple strategies).",
    )
    p.add_argument(
        "--warp",
        action="store_true",
        help="Try perspective warp using detected page corners (tighter crop). Falls back if not detected.",
    )
    p.add_argument("--padding-pct", type=float, default=0.008, help="Crop padding relative to max dim.")
    p.add_argument("--padding-px", type=int, default=8, help="Crop padding minimum pixels.")
    p.add_argument(
        "--crop-expand",
        type=float,
        default=0.02,
        help="Expand detected page box by this fraction (helps avoid cutting corners).",
    )
    p.add_argument(
        "--min-crop-area-ratio",
        type=float,
        default=0.30,
        help="Reject crop if resulting area is too small (prevents cropping a small article).",
    )
    p.add_argument("--skip-existing", action="store_true", help="Skip files that already exist in output.")
    p.add_argument("--max-files", type=int, default=0, help="Process at most N files (0 = no limit).")
    p.add_argument(
        "--review",
        action="store_true",
        help="Write a simple HTML review page with input/output thumbnails under output/_review/.",
    )
    p.add_argument("--review-max-size", type=int, default=650, help="Max dimension for review thumbnails.")
    p.add_argument("--ocr", action="store_true", help="Run Tesseract OCR on each output image and write .txt next to it.")
    return p.parse_args()


def imread_unicode(path: Path) -> Optional[np.ndarray]:
    # Prefer PIL for correct EXIF orientation (phone photos often use EXIF rotate without rotating pixels).
    if Image is not None and ImageOps is not None:
        try:
            with Image.open(path) as im:
                im = ImageOps.exif_transpose(im)
                im = im.convert("RGB")
                rgb = np.array(im)
                return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        except Exception:
            pass

    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def iter_images(input_dir: Path, recursive: bool) -> Iterable[Path]:
    if recursive:
        for p in input_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                yield p
    else:
        for p in input_dir.iterdir():
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                yield p


def resize_max_dim(img: np.ndarray, max_dim: int) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    scale = 1.0
    if max(h, w) > max_dim and max_dim > 0:
        scale = max(h, w) / max_dim
        new_w = int(round(w / scale))
        new_h = int(round(h / scale))
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return resized, scale
    return img, 1.0


def _score_contour(c: np.ndarray, img_w: int, img_h: int) -> float:
    img_area = float(img_w * img_h)
    area = float(cv2.contourArea(c))
    area_ratio = area / img_area if img_area > 0 else 0.0
    if area_ratio > 0.98:
        return -1.0
    rect = cv2.minAreaRect(c)
    (rw, rh) = rect[1]
    if rw <= 1 or rh <= 1:
        return -1.0
    rect_area = float(rw * rh)
    rect_ratio = rect_area / img_area if rect_area > 0 else 0.0
    rectangularity = float(area / rect_area) if rect_area > 0 else 0.0
    aspect = max(rw, rh) / max(1.0, min(rw, rh))
    if aspect > 6.0:
        return -1.0
    if area_ratio < 0.04 or rect_ratio < 0.10:
        return -1.0
    x, y, ww, hh = cv2.boundingRect(c)
    bbox_ratio = float((ww * hh) / max(1.0, img_area))
    if bbox_ratio > 0.97:
        return -1.0
    touches = x <= 1 or y <= 1 or (x + ww) >= (img_w - 1) or (y + hh) >= (img_h - 1)
    border_penalty = 25.0 if touches else 0.0
    # Prefer big page-like rectangles; keep rectangularity only as a soft preference.
    return (rect_ratio * 100.0) + (area_ratio * 30.0) + (rectangularity * 10.0) - border_penalty


def _contour_from_edges(small_bgr: np.ndarray) -> Optional[np.ndarray]:
    gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(gray, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    edges = cv2.dilate(edges, None, iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    h, w = small_bgr.shape[:2]
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    best = None
    best_score = -1.0
    for c in contours[:50]:
        s = _score_contour(c, w, h)
        if s > best_score:
            best_score = s
            best = c
    if best is None or best_score < 0:
        return None
    return best


def _contour_from_brightness(small_bgr: np.ndarray) -> Optional[np.ndarray]:
    # Segment "bright paper" vs darker background. Works well on carpet/table.
    gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)

    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Decide polarity: paper should be white and likely not the entire image.
    white_ratio = float((th > 0).mean())
    if white_ratio > 0.80:
        th = cv2.bitwise_not(th)

    # Light morphology to connect the page region without swallowing the whole frame.
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel_close, iterations=1)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel_open, iterations=1)

    # Choose the largest bright component that does NOT touch the image border.
    num, labels, stats, _ = cv2.connectedComponentsWithStats(th, connectivity=8)
    if num > 1:
        h, w = th.shape[:2]
        img_area = float(w * h)
        best_label = None
        best_score = -1.0
        for lbl in range(1, num):
            x, y, ww, hh, area = stats[lbl]
            if area < 2000:
                continue
            bbox_ratio = float((ww * hh) / max(1.0, img_area))
            touches = x <= 1 or y <= 1 or (x + ww) >= (w - 1) or (y + hh) >= (h - 1)
            if bbox_ratio > 0.98 and touches:
                # This is basically the whole frame - ignore.
                continue
            border_penalty = 0.15 * img_area if touches else 0.0
            score = float(area) - border_penalty
            if score > best_score:
                best_score = score
                best_label = lbl

        if best_label is None:
            return None

        th = (labels == best_label).astype(np.uint8) * 255
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel_close, iterations=1)

    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def find_document_contour(img_bgr: np.ndarray, detect_max_size: int, method: str) -> tuple[Optional[np.ndarray], str]:
    small, scale = resize_max_dim(img_bgr, detect_max_size)
    h, w = small.shape[:2]

    candidates: list[tuple[np.ndarray, str, float]] = []

    if method in ("auto", "edges"):
        c = _contour_from_edges(small)
        if c is not None:
            candidates.append((c, "edges", _score_contour(c, w, h)))

    if method in ("auto", "brightness"):
        c = _contour_from_brightness(small)
        if c is not None:
            candidates.append((c, "brightness", _score_contour(c, w, h)))

    if not candidates:
        return None, "none"

    best_c, best_m, best_s = max(candidates, key=lambda t: t[2])
    if best_s < 0:
        # Fall back to the biggest contour from whatever we have.
        best_c, best_m, _ = max(candidates, key=lambda t: cv2.contourArea(t[0]))

    if scale != 1.0:
        best_c = (best_c.astype(np.float32) * scale).astype(np.int32)
    return best_c, best_m

    h, w = small.shape[:2]
    img_area = float(h * w)

    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    best = None
    best_score = -1.0
    for c in contours[:30]:
        area = float(cv2.contourArea(c))
        area_ratio = area / img_area
        if area_ratio < 0.05:
            continue

        rect = cv2.minAreaRect(c)
        (rw, rh) = rect[1]
        if rw <= 1 or rh <= 1:
            continue
        rect_area = float(rw * rh)
        rect_ratio = rect_area / img_area
        if rect_ratio < 0.12:
            continue

        rectangularity = 0.0 if rect_area <= 0 else float(area / rect_area)
        aspect = max(rw, rh) / max(1.0, min(rw, rh))
        if aspect > 6.0:
            continue

        # Prefer big page-like rectangles; keep rectangularity only as a soft preference
        score = (rect_ratio * 100.0) + (area_ratio * 30.0) + (rectangularity * 10.0)
        if score > best_score:
            best_score = score
            best = c

    if best is None:
        best = contours[0]

    if scale != 1.0:
        best = (best.astype(np.float32) * scale).astype(np.int32)
    return best


def rect_deskew_angle_deg(rect: tuple[tuple[float, float], tuple[float, float], float]) -> float:
    (_, (w, h), angle) = rect
    if w <= 0 or h <= 0:
        return 0.0
    # OpenCV's angle conventions are quirky; this mapping makes the rectangle axis-aligned.
    if w < h:
        return angle
    return angle + 90.0


def rotate_bound_white(img: np.ndarray, angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)

    cos = abs(M[0, 0])
    sin = abs(M[0, 1])
    new_w = int(round((h * sin) + (w * cos)))
    new_h = int(round((h * cos) + (w * sin)))

    M[0, 2] += (new_w / 2.0) - center[0]
    M[1, 2] += (new_h / 2.0) - center[1]

    rotated = cv2.warpAffine(
        img,
        M,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    return rotated, M


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    # pts: (4,2)
    pts = pts.astype(np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def _expand_quad(quad: np.ndarray, expand_pct: float, img_w: int, img_h: int) -> np.ndarray:
    if expand_pct <= 0:
        return quad
    c = quad.mean(axis=0, keepdims=True)
    out = c + (quad - c) * (1.0 + float(expand_pct))
    out[:, 0] = np.clip(out[:, 0], 0, img_w - 1)
    out[:, 1] = np.clip(out[:, 1], 0, img_h - 1)
    return out.astype(np.float32)


def warp_perspective_from_contour(img_bgr: np.ndarray, contour: np.ndarray) -> Optional[np.ndarray]:
    h, w = img_bgr.shape[:2]
    peri = cv2.arcLength(contour, True)
    if peri <= 0:
        return None

    approx = None
    for eps in (0.015, 0.02, 0.03, 0.04):
        a = cv2.approxPolyDP(contour, eps * peri, True)
        if len(a) == 4 and cv2.isContourConvex(a):
            approx = a.reshape(4, 2)
            break
    if approx is None:
        return None

    area = float(cv2.contourArea(approx))
    if area / float(w * h) < 0.12:
        return None

    quad = _order_quad_points(approx)
    quad = _expand_quad(quad, expand_pct=0.01, img_w=w, img_h=h)

    (tl, tr, br, bl) = quad
    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)

    maxW = int(round(max(widthA, widthB)))
    maxH = int(round(max(heightA, heightB)))
    if maxW < 200 or maxH < 200:
        return None

    dst = np.array([[0, 0], [maxW - 1, 0], [maxW - 1, maxH - 1], [0, maxH - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(quad, dst)
    warped = cv2.warpPerspective(
        img_bgr,
        M,
        (maxW, maxH),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    return warped


def crop_and_deskew(
    img_bgr: np.ndarray,
    detect_max_size: int,
    padding_px: int,
    padding_pct: float,
    crop_expand: float,
    min_area_ratio: float,
    crop_method: str,
    warp: bool,
) -> CropResult:
    contour, method = find_document_contour(img_bgr, detect_max_size=detect_max_size, method=crop_method)
    if contour is None:
        return CropResult(image=img_bgr, ok=False, deskew_angle_deg=0.0, area_ratio=1.0, method="none")

    # Optional: try perspective warp first (tight crop; removes corner background).
    # If it fails, fall back to safe rectangular crop.
    if warp:
        warped = warp_perspective_from_contour(img_bgr, contour)
        if warped is not None:
            in_area = float(img_bgr.shape[0] * img_bgr.shape[1])
            out_area = float(warped.shape[0] * warped.shape[1])
            ratio = out_area / max(1.0, in_area)
            if ratio >= float(min_area_ratio):
                return CropResult(image=warped, ok=True, deskew_angle_deg=0.0, area_ratio=ratio, method=f"{method}+warp")

    rect = cv2.minAreaRect(contour)
    angle = rect_deskew_angle_deg(rect)
    # Deskew should only correct small tilt. Big angles are usually a detection artifact; ignore.
    if abs(angle) > 35.0:
        angle = 0.0

    rotated, M = rotate_bound_white(img_bgr, angle_deg=angle)

    box = cv2.boxPoints(rect).astype(np.float32)
    box_rot = cv2.transform(box[None, :, :], M)[0]
    x_min, y_min = box_rot.min(axis=0)
    x_max, y_max = box_rot.max(axis=0)

    h, w = rotated.shape[:2]
    pad = max(padding_px, int(round(padding_pct * max(h, w))))
    # Expand proportional to detected page size to avoid shaving corners.
    box_w = float(max(1.0, x_max - x_min))
    box_h = float(max(1.0, y_max - y_min))
    expand = int(round(max(box_w, box_h) * max(0.0, float(crop_expand))))
    pad = pad + expand
    x1 = max(0, int(np.floor(x_min - pad)))
    y1 = max(0, int(np.floor(y_min - pad)))
    x2 = min(w, int(np.ceil(x_max + pad)))
    y2 = min(h, int(np.ceil(y_max + pad)))

    if x2 - x1 < 50 or y2 - y1 < 50:
        return CropResult(image=img_bgr, ok=False, deskew_angle_deg=0.0, area_ratio=1.0, method=method)

    cropped = rotated[y1:y2, x1:x2].copy()
    ratio = float((cropped.shape[0] * cropped.shape[1]) / max(1.0, rotated.shape[0] * rotated.shape[1]))
    if ratio < float(min_area_ratio):
        return CropResult(image=img_bgr, ok=False, deskew_angle_deg=0.0, area_ratio=ratio, method=method)
    return CropResult(image=cropped, ok=True, deskew_angle_deg=angle, area_ratio=ratio, method=method)


OSD_ROTATE_RE = re.compile(r"^Rotate:\s*(\d+)\s*$", re.MULTILINE)
OSD_CONF_RE = re.compile(r"^Orientation confidence:\s*([0-9.]+)\s*$", re.MULTILINE)


def run_tesseract_osd(
    tesseract_exe: str,
    tessdata_dir: str,
    img_bgr: np.ndarray,
    max_size: int,
    tmpdir: Path,
) -> OSDResult:
    small, _ = resize_max_dim(img_bgr, max_size)
    tmp_path = tmpdir / "osd.png"
    cv2.imwrite(str(tmp_path), small)

    env = os.environ.copy()
    env["TESSDATA_PREFIX"] = tessdata_dir
    cmd = [
        tesseract_exe,
        str(tmp_path),
        "stdout",
        "--psm",
        "0",
        "-l",
        "osd",
        "--dpi",
        "300",
    ]
    out = subprocess.check_output(
        cmd,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )

    rotate_m = OSD_ROTATE_RE.search(out)
    conf_m = OSD_CONF_RE.search(out)
    rotate = int(rotate_m.group(1)) if rotate_m else None
    conf = float(conf_m.group(1)) if conf_m else None
    return OSDResult(rotate_deg=rotate, orient_conf=conf, raw_text=out)


def rotate_90_ccw(img: np.ndarray, ccw_deg: int) -> np.ndarray:
    ccw_deg %= 360
    if ccw_deg == 0:
        return img
    if ccw_deg == 90:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if ccw_deg == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if ccw_deg == 270:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    raise ValueError(f"Unsupported rotation: {ccw_deg}")


def ocr_tsv_score(
    tesseract_exe: str,
    tessdata_dir: str,
    lang: str,
    img_bgr: np.ndarray,
    max_size: int,
    tmp_path: Path,
) -> float:
    small, _ = resize_max_dim(img_bgr, max_size)
    cv2.imwrite(str(tmp_path), small)

    env = os.environ.copy()
    env["TESSDATA_PREFIX"] = tessdata_dir

    cmd = [
        tesseract_exe,
        str(tmp_path),
        "stdout",
        "--psm",
        "6",
        "-l",
        lang,
        "--dpi",
        "300",
        "tsv",
    ]
    out = subprocess.check_output(
        cmd,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    lines = [ln for ln in out.splitlines() if ln.strip()]
    if len(lines) < 2 or "\t" not in lines[0]:
        return 0.0

    header = lines[0].split("\t")
    try:
        idx_level = header.index("level")
        idx_conf = header.index("conf")
        idx_text = header.index("text")
    except ValueError:
        return 0.0

    good_word_confs = []
    good_chars = 0
    good_words = 0
    all_words = 0
    for ln in lines[1:]:
        cols = ln.split("\t")
        if len(cols) <= max(idx_level, idx_conf, idx_text):
            continue
        try:
            level = int(cols[idx_level])
            conf = float(cols[idx_conf])
        except ValueError:
            continue
        if level != 5 or conf < 0:
            continue
        txt = (cols[idx_text] or "").strip()
        if not txt:
            continue
        all_words += 1
        alnum = sum(ch.isalnum() for ch in txt)
        has_alpha = any(ch.isalpha() for ch in txt)
        if alnum >= 2 and has_alpha and conf >= 60.0:
            good_words += 1
            good_chars += alnum
            good_word_confs.append(conf)

    if good_words == 0:
        # Very weak OCR: prefer rotations that at least produce more word boxes.
        return float(all_words)
    mean_good = float(sum(good_word_confs) / len(good_word_confs)) if good_word_confs else 0.0
    return float(good_chars) + (good_words * 12.0) + (mean_good * 2.0) + (all_words * 0.5)


def run_ocr_to_txt(
    tesseract_exe: str,
    tessdata_dir: str,
    lang: str,
    image_path: Path,
    txt_base_path: Path,
) -> None:
    env = os.environ.copy()
    env["TESSDATA_PREFIX"] = tessdata_dir
    cmd = [
        tesseract_exe,
        str(image_path),
        str(txt_base_path),
        "-l",
        lang,
    ]
    subprocess.check_output(
        cmd,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )


def write_review_assets(
    review_dir: Path,
    rel: Path,
    input_img: np.ndarray,
    output_img: np.ndarray,
    max_size: int,
) -> tuple[Path, Path]:
    in_thumb_dir = review_dir / "in"
    out_thumb_dir = review_dir / "out"
    in_thumb = in_thumb_dir / rel.with_suffix(".jpg")
    out_thumb = out_thumb_dir / rel.with_suffix(".jpg")

    ensure_dir(in_thumb.parent)
    ensure_dir(out_thumb.parent)

    def _thumb(img: np.ndarray) -> np.ndarray:
        small, _ = resize_max_dim(img, max_size)
        return small

    save_image(in_thumb, _thumb(input_img), fmt="jpg", jpeg_quality=80)
    save_image(out_thumb, _thumb(output_img), fmt="jpg", jpeg_quality=80)
    return in_thumb, out_thumb


def autorotate_by_text(
    tesseract_exe: str,
    tessdata_dir: str,
    lang: str,
    rotate_strategy: str,
    osd_min_conf: float,
    img_bgr: np.ndarray,
    osd_max_size: int,
    ocr_max_size: int,
    tmpdir: Path,
) -> RotateResult:
    osd = OSDResult(rotate_deg=None, orient_conf=None, raw_text="")
    if rotate_strategy in ("hybrid", "osd_only"):
        osd = run_tesseract_osd(
            tesseract_exe=tesseract_exe,
            tessdata_dir=tessdata_dir,
            img_bgr=img_bgr,
            max_size=osd_max_size,
            tmpdir=tmpdir,
        )

    if rotate_strategy == "osd_only":
        if osd.rotate_deg is None:
            return RotateResult(
                image=img_bgr,
                method="none",
                osd_rotate_deg=osd.rotate_deg,
                osd_orient_conf=osd.orient_conf,
                chosen_ccw_deg=0,
                fallback_scores=None,
            )
        chosen_ccw = (360 - int(osd.rotate_deg)) % 360
        out_img = rotate_90_ccw(img_bgr, chosen_ccw)
        return RotateResult(
            image=out_img,
            method="osd",
            osd_rotate_deg=osd.rotate_deg,
            osd_orient_conf=osd.orient_conf,
            chosen_ccw_deg=chosen_ccw,
            fallback_scores=None,
        )

    if rotate_strategy == "hybrid" and osd.rotate_deg is not None and osd.orient_conf is not None and osd.orient_conf >= osd_min_conf:
        # Tesseract OSD reports clockwise degrees needed to correct; convert to CCW for OpenCV.
        chosen_ccw = (360 - int(osd.rotate_deg)) % 360
        out_img = rotate_90_ccw(img_bgr, chosen_ccw)
        return RotateResult(
            image=out_img,
            method="osd",
            osd_rotate_deg=osd.rotate_deg,
            osd_orient_conf=osd.orient_conf,
            chosen_ccw_deg=chosen_ccw,
            fallback_scores=None,
        )

    scores: dict[int, float] = {}
    tmp_path = tmpdir / "ocr.png"
    best_ccw = 0
    best_score = -1.0
    for ccw in (0, 90, 180, 270):
        img_rot = rotate_90_ccw(img_bgr, ccw)
        try:
            score = ocr_tsv_score(
                tesseract_exe=tesseract_exe,
                tessdata_dir=tessdata_dir,
                lang=lang,
                img_bgr=img_rot,
                max_size=ocr_max_size,
                tmp_path=tmp_path,
            )
        except subprocess.CalledProcessError:
            score = 0.0
        scores[ccw] = score
        if score > best_score:
            best_score = score
            best_ccw = ccw

    out_img = rotate_90_ccw(img_bgr, best_ccw)
    return RotateResult(
        image=out_img,
        method="fallback",
        osd_rotate_deg=osd.rotate_deg,
        osd_orient_conf=osd.orient_conf,
        chosen_ccw_deg=best_ccw,
        fallback_scores=scores,
    )


def save_image(path: Path, img_bgr: np.ndarray, fmt: str, jpeg_quality: int) -> None:
    ensure_dir(path.parent)
    if fmt == "jpg":
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(np.clip(jpeg_quality, 1, 100))]
    else:
        params = []
    ok, buf = cv2.imencode(f".{fmt}", img_bgr, params)
    if not ok:
        raise RuntimeError("Failed to encode output image")
    buf.tofile(str(path))


def main() -> int:
    args = parse_args()

    input_dir = Path(args.input).resolve()
    output_dir = Path(args.output).resolve()
    ensure_dir(output_dir)

    if str(args.output_mode) == "include-root":
        output_dir = output_dir / input_dir.name
        ensure_dir(output_dir)

    tesseract_exe = str(Path(args.tesseract))
    tessdata_dir = str(Path(args.tessdata))

    if not Path(tesseract_exe).exists():
        print(f"ERROR: tesseract.exe not found: {tesseract_exe}", file=sys.stderr)
        return 2
    if not Path(tessdata_dir).exists():
        print(f"ERROR: tessdata dir not found: {tessdata_dir}", file=sys.stderr)
        return 2

    log_path = output_dir / "_log.csv"
    write_header = not log_path.exists()
    log_f = log_path.open("a", newline="", encoding="utf-8")
    writer = csv.writer(log_f)
    if write_header:
        writer.writerow(
            [
                "input",
                "output",
                "crop_ok",
                "deskew_angle_deg",
                "crop_area_ratio",
                "crop_method",
                "osd_rotate_deg",
                "osd_orient_conf",
                "rotate_method",
                "chosen_ccw_deg",
                "fallback_scores",
                "ocr_txt",
                "ocr_ok",
                "error",
            ]
        )

    failed_root = output_dir / "_failed"
    processed = 0
    failed = 0
    review_rows: list[dict[str, str]] = []
    review_dir = output_dir / "_review"

    exclude_roots: list[Path] = []
    try:
        if output_dir.is_relative_to(input_dir):
            exclude_roots.append(output_dir)
    except AttributeError:
        # Python < 3.9 compatibility (not expected here, but keep safe).
        pass

    with tempfile.TemporaryDirectory(prefix="newspapers_") as td:
        tmpdir = Path(td)
        for in_path in iter_images(input_dir, recursive=args.recursive):
            if exclude_roots:
                try:
                    if any(in_path.is_relative_to(ex_root) for ex_root in exclude_roots):
                        continue
                except AttributeError:
                    pass

            rel = in_path.relative_to(input_dir)
            out_rel = rel.with_suffix(f".{args.format}")
            out_path = output_dir / out_rel
            ocr_txt_path = out_path.with_suffix(".txt")

            if out_path.exists() and args.skip_existing:
                if args.ocr and (not ocr_txt_path.exists()):
                    try:
                        run_ocr_to_txt(
                            tesseract_exe=tesseract_exe,
                            tessdata_dir=tessdata_dir,
                            lang=str(args.lang),
                            image_path=out_path,
                            txt_base_path=out_path.with_suffix(""),
                        )
                        writer.writerow(
                            [
                                str(in_path),
                                str(out_path),
                                "",
                                "",
                                "",
                                "",
                                "",
                                "",
                                "skip",
                                "",
                                "",
                                str(ocr_txt_path),
                                1,
                                "",
                            ]
                        )
                    except Exception as e:
                        writer.writerow(
                            [
                                str(in_path),
                                str(out_path),
                                "",
                                "",
                                "",
                                "",
                                "",
                                "",
                                "skip",
                                "",
                                "",
                                str(ocr_txt_path),
                                0,
                                repr(e),
                            ]
                        )
                continue
            if int(args.max_files) > 0 and processed >= int(args.max_files):
                break
            processed += 1

            err = ""
            try:
                img = imread_unicode(in_path)
                if img is None:
                    raise RuntimeError("Failed to read image")

                crop_res = crop_and_deskew(
                    img,
                    detect_max_size=int(args.detect_max_size),
                    padding_px=int(args.padding_px),
                    padding_pct=float(args.padding_pct),
                    crop_expand=float(args.crop_expand),
                    min_area_ratio=float(args.min_crop_area_ratio),
                    crop_method=str(args.crop_method),
                    warp=bool(args.warp),
                )

                rot_res = autorotate_by_text(
                    tesseract_exe=tesseract_exe,
                    tessdata_dir=tessdata_dir,
                    lang=str(args.lang),
                    rotate_strategy=str(args.rotate_strategy),
                    osd_min_conf=float(args.osd_min_conf),
                    img_bgr=crop_res.image,
                    osd_max_size=int(args.osd_max_size),
                    ocr_max_size=int(args.ocr_max_size),
                    tmpdir=tmpdir,
                )

                save_image(out_path, rot_res.image, fmt=args.format, jpeg_quality=int(args.jpeg_quality))

                ocr_ok = ""
                if args.ocr:
                    try:
                        run_ocr_to_txt(
                            tesseract_exe=tesseract_exe,
                            tessdata_dir=tessdata_dir,
                            lang=str(args.lang),
                            image_path=out_path,
                            txt_base_path=out_path.with_suffix(""),
                        )
                        ocr_ok = "1"
                    except Exception:
                        ocr_ok = "0"
                if args.review:
                    in_thumb, out_thumb = write_review_assets(
                        review_dir=review_dir,
                        rel=out_rel,
                        input_img=img,
                        output_img=rot_res.image,
                        max_size=int(args.review_max_size),
                    )
                    review_rows.append(
                        {
                            "rel": str(out_rel).replace("\\", "/"),
                            "in": str(in_thumb.relative_to(output_dir)).replace("\\", "/"),
                            "out": str(out_thumb.relative_to(output_dir)).replace("\\", "/"),
                            "method": rot_res.method,
                            "ccw": str(rot_res.chosen_ccw_deg),
                            "osd_rotate": "" if rot_res.osd_rotate_deg is None else str(rot_res.osd_rotate_deg),
                            "osd_conf": "" if rot_res.osd_orient_conf is None else f"{rot_res.osd_orient_conf:.2f}",
                            "crop_ok": "1" if crop_res.ok else "0",
                            "crop_ratio": f"{crop_res.area_ratio:.3f}",
                        }
                    )

                writer.writerow(
                    [
                            str(in_path),
                            str(out_path),
                            int(crop_res.ok),
                            f"{crop_res.deskew_angle_deg:.3f}",
                            f"{crop_res.area_ratio:.4f}",
                            crop_res.method,
                            "" if rot_res.osd_rotate_deg is None else int(rot_res.osd_rotate_deg),
                            "" if rot_res.osd_orient_conf is None else f"{rot_res.osd_orient_conf:.3f}",
                            rot_res.method,
                            rot_res.chosen_ccw_deg,
                            "" if rot_res.fallback_scores is None else rot_res.fallback_scores,
                            str(ocr_txt_path) if args.ocr else "",
                            ocr_ok,
                            "",
                        ]
                    )
            except Exception as e:
                failed += 1
                err = repr(e)
                try:
                    failed_path = failed_root / rel
                    ensure_dir(failed_path.parent)
                    shutil.copy2(in_path, failed_path)
                except Exception:
                    pass
                writer.writerow(
                    [
                        str(in_path),
                        str(out_path),
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        str(ocr_txt_path) if args.ocr else "",
                        "",
                        err,
                    ]
                )

            if processed % 10 == 0:
                log_f.flush()
                print(f"Processed {processed} files (failed {failed})...")

    if args.review and review_rows:
        ensure_dir(review_dir)
        html_path = review_dir / "index.html"
        rows_html = []
        for r in review_rows:
            rows_html.append(
                "<tr>"
                f"<td>{html_escape(r['rel'])}</td>"
                f"<td><a href=\"../{html_escape(r['in'])}\"><img src=\"../{html_escape(r['in'])}\" style=\"max-width:340px\"></a></td>"
                f"<td><a href=\"../{html_escape(r['out'])}\"><img src=\"../{html_escape(r['out'])}\" style=\"max-width:340px\"></a></td>"
                f"<td>{html_escape(r['method'])}</td>"
                f"<td>{html_escape(r['ccw'])}</td>"
                f"<td>{html_escape(r['osd_rotate'])}</td>"
                f"<td>{html_escape(r['osd_conf'])}</td>"
                f"<td>{html_escape(r['crop_ok'])}</td>"
                f"<td>{html_escape(r['crop_ratio'])}</td>"
                "</tr>"
            )
        html_doc = (
            "<!doctype html><html><head><meta charset=\"utf-8\">"
            "<title>Review</title>"
            "<style>body{font-family:Segoe UI,Arial,sans-serif}table{border-collapse:collapse}"
            "td,th{border:1px solid #ddd;padding:6px;vertical-align:top}th{background:#f5f5f5;position:sticky;top:0}"
            "</style></head><body>"
            "<h2>Crop+Rotate review</h2>"
            "<p>Click images to open full-size thumbnails. Paths are relative to output root.</p>"
            "<table><thead><tr>"
            "<th>File</th><th>Input</th><th>Output</th><th>Method</th><th>Chosen CCW</th>"
            "<th>OSD rotate</th><th>OSD conf</th><th>Crop ok</th>"
            "<th>Crop ratio</th>"
            "</tr></thead><tbody>"
            + "".join(rows_html)
            + "</tbody></table></body></html>"
        )
        html_path.write_text(html_doc, encoding="utf-8")

    log_f.flush()
    log_f.close()
    print(f"Finished. Processed {processed} files, failed {failed}. Log: {log_path}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
