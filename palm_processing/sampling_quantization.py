"""
Phase 1 — Image Sampling & Quantization Module
===============================================
Standardizes every uploaded palm image:
  - Resizes to consistent resolution (512×512) while maintaining aspect ratio
  - Applies intensity quantization to reduce noise and standardize brightness
  - Normalizes brightness distribution across images
"""

import cv2
import numpy as np
from typing import Dict, Tuple
import base64


# ── Configuration ───────────────────────────────────────────
TARGET_SIZE = 512               # Standard output resolution
QUANTIZATION_LEVELS = 64        # Reduce 256 intensity levels to 64
CLAHE_CLIP_LIMIT = 2.0          # Adaptive histogram equalization clip
CLAHE_GRID_SIZE = (8, 8)        # Tile grid for CLAHE


def resize_with_aspect_ratio(image: np.ndarray, target_size: int = TARGET_SIZE) -> Tuple[np.ndarray, Dict]:
    """
    Resize image to target_size × target_size while maintaining aspect ratio.
    Uses letterboxing (padding) to fill the remaining space.
    
    Image Sampling: Reduces spatial resolution to a consistent grid.
    """
    h, w = image.shape[:2]
    scale = target_size / max(h, w)
    new_w = int(w * scale)
    new_h = int(h * scale)

    # Use INTER_AREA for downscaling (best quality), INTER_LINEAR for upscaling
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_w, new_h), interpolation=interpolation)

    # Create black canvas and center the resized image
    canvas = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    y_offset = (target_size - new_h) // 2
    x_offset = (target_size - new_w) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized

    metadata = {
        "original_size": {"width": w, "height": h},
        "target_size": target_size,
        "scale_factor": round(scale, 4),
        "resized_size": {"width": new_w, "height": new_h},
        "padding": {
            "top": y_offset,
            "bottom": target_size - y_offset - new_h,
            "left": x_offset,
            "right": target_size - x_offset - new_w
        },
        "interpolation": "INTER_AREA" if scale < 1 else "INTER_LINEAR"
    }

    return canvas, metadata


def quantize_intensity(gray: np.ndarray, levels: int = QUANTIZATION_LEVELS) -> Tuple[np.ndarray, Dict]:
    """
    Intensity Quantization.
    Reduces the number of intensity levels to suppress noise and
    standardize the brightness distribution across different images.
    
    Maps 256 levels → `levels` discrete bins, then rescales back to 0-255.
    """
    # Quantize: floor(pixel / bin_size) * bin_size + bin_size/2
    bin_size = 256 / levels
    quantized = (np.floor(gray / bin_size) * bin_size + bin_size / 2).astype(np.uint8)

    # Compute before/after statistics
    original_unique = len(np.unique(gray))
    quantized_unique = len(np.unique(quantized))

    metadata = {
        "quantization_levels": levels,
        "bin_size": round(bin_size, 2),
        "original_unique_intensities": original_unique,
        "quantized_unique_intensities": quantized_unique,
        "reduction_ratio": round(1 - quantized_unique / original_unique, 4) if original_unique > 0 else 0
    }

    return quantized, metadata


def normalize_brightness(image: np.ndarray) -> Tuple[np.ndarray, Dict]:
    """
    Brightness Normalization using CLAHE (Contrast Limited Adaptive Histogram Equalization).
    Applies localized histogram equalization to normalize brightness distribution
    without over-amplifying noise.
    
    Works on the luminance channel in YCbCr space to preserve color information.
    """
    # Convert to YCbCr to work on luminance channel only
    ycbcr = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    y_channel, cr, cb = cv2.split(ycbcr)

    # Before stats
    before_mean = float(np.mean(y_channel))
    before_std = float(np.std(y_channel))

    # Apply CLAHE
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_GRID_SIZE)
    y_equalized = clahe.apply(y_channel)

    # After stats
    after_mean = float(np.mean(y_equalized))
    after_std = float(np.std(y_equalized))

    # Merge back
    merged = cv2.merge([y_equalized, cr, cb])
    result = cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)

    metadata = {
        "method": "CLAHE",
        "clip_limit": CLAHE_CLIP_LIMIT,
        "grid_size": list(CLAHE_GRID_SIZE),
        "before": {"mean_brightness": round(before_mean, 2), "std_brightness": round(before_std, 2)},
        "after": {"mean_brightness": round(after_mean, 2), "std_brightness": round(after_std, 2)},
        "brightness_shift": round(after_mean - before_mean, 2),
        "contrast_change": round(after_std - before_std, 2)
    }

    return result, metadata


def standardize_image(image: np.ndarray) -> Tuple[np.ndarray, Dict]:
    """
    Full standardization pipeline:
      1. Resize to 512×512 with aspect ratio preservation
      2. Normalize brightness with CLAHE
      3. Quantize intensity to reduce noise
    
    Returns the standardized image and complete processing metadata.
    """
    logs = []

    # Step 1: Resize
    resized, resize_meta = resize_with_aspect_ratio(image, TARGET_SIZE)
    logs.append({"step": "resize", "details": resize_meta})

    # Step 2: Brightness normalization
    normalized, brightness_meta = normalize_brightness(resized)
    logs.append({"step": "brightness_normalization", "details": brightness_meta})

    # Step 3: Quantization on grayscale (for analysis), keep color for output
    gray = cv2.cvtColor(normalized, cv2.COLOR_BGR2GRAY)
    quantized_gray, quant_meta = quantize_intensity(gray, QUANTIZATION_LEVELS)
    logs.append({"step": "quantization", "details": quant_meta})

    # Generate before/after comparison data
    _, original_buf = cv2.imencode(".jpg", cv2.resize(image, (TARGET_SIZE, TARGET_SIZE)), [cv2.IMWRITE_JPEG_QUALITY, 85])
    _, processed_buf = cv2.imencode(".jpg", normalized, [cv2.IMWRITE_JPEG_QUALITY, 85])

    return normalized, {
        "pipeline": logs,
        "output_resolution": f"{TARGET_SIZE}x{TARGET_SIZE}",
        "original_b64": base64.b64encode(original_buf).decode("utf-8"),
        "processed_b64": base64.b64encode(processed_buf).decode("utf-8"),
    }
