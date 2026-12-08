"""Shared deterministic preprocessing and bounded upload decoding."""
import io
import warnings

import cv2
import numpy as np
from PIL import Image

MAX_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 24_000_000
MEAN = np.array([.485, .456, .406], np.float32)
STD = np.array([.229, .224, .225], np.float32)


def decode(source, max_pixels=MAX_PIXELS):
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(source) as image:
            if image.format not in {"PNG", "JPEG"} or image.width * image.height > max_pixels:
                raise ValueError("Expected a PNG or JPEG within the pixel limit")
            if min(image.size) < 32 or getattr(image, "n_frames", 1) != 1:
                raise ValueError("Expected one image with dimensions at least 32 pixels")
            return np.asarray(image.convert("RGB"))


def upload(content):
    if not content or len(content) > MAX_BYTES:
        raise ValueError("Expected an image of at most 12 MiB")
    return decode(io.BytesIO(content))


def bounds(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mask = (gray > 12).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = gray.shape
    if not contours:
        return 0, 0, w, h
    x, y, width, height = cv2.boundingRect(max(contours, key=cv2.contourArea))
    if width * height < .2 * w * h:
        return 0, 0, w, h
    pad = max(2, round(.04 * max(width, height)))
    return max(0, x-pad), max(0, y-pad), min(w, x+width+pad), min(h, y+height+pad)


def quality(rgb):
    small = cv2.resize(rgb, (384, 384), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    foreground = gray[gray > 12]
    mean = float(foreground.mean()) if foreground.size else 0.
    contrast = float(foreground.std()) if foreground.size else 0.
    blur = float(cv2.Laplacian(gray, cv2.CV_64F)[gray > 12].var()) if foreground.size else 0.
    dark = float((gray <= 12).mean())
    clipped = float((gray >= 250).mean())
    flags = [name for name, triggered in {
        "dark": mean < 35, "low_contrast": contrast < 12, "blur": blur < 15,
        "large_dark_area": dark > .70, "highlight_clipping": clipped > .08,
    }.items() if triggered]
    return dict(brightness=mean, contrast=contrast, blur=blur, dark_fraction=dark,
                clipped_fraction=clipped, flags=flags, review=bool(flags))


def prepare(rgb, size, enhanced=False):
    h, w = rgb.shape[:2]
    box = bounds(rgb) if enhanced else (0, 0, w, h)
    x1, y1, x2, y2 = box
    pixels = cv2.resize(rgb[y1:y2, x1:x2], (size, size), interpolation=cv2.INTER_AREA)
    if enhanced:
        lab = cv2.cvtColor(pixels, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(lab[:, :, 0])
        pixels = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return pixels, box


def normalize(pixels):
    return ((pixels.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1).copy()
