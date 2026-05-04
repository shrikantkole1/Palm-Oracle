"""
Phase 2 — Image Enhancement Engine
====================================
Implements all enhancement techniques from Unit 2:
  - Image Negative Transformation
  - Contrast Stretching
  - Global Histogram Equalization
  - CLAHE (Local Histogram Equalization)
  - Gray-Level Slicing
  - Bit-Plane Slicing

Each operation can run independently or be combined adaptively
based on the image's quality characteristics.
"""

import cv2
import numpy as np
import base64
from typing import Dict, List, Tuple


def _encode_preview(image: np.ndarray, quality: int = 80) -> str:
    """Encode grayscale or BGR image to base64 JPEG."""
    _, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf).decode("utf-8")


# ── Individual Enhancement Operations ──────────────────────

def image_negative(gray: np.ndarray) -> Tuple[np.ndarray, Dict]:
    """
    Image Negative (Complement) Transformation.
    s = L - 1 - r, where L = 256.
    Useful for enhancing white/light detail in dark regions of palm images.
    """
    negative = 255 - gray
    return negative, {
        "operation": "image_negative",
        "formula": "s = 255 - r",
        "description": "Inverts intensity values to reveal details hidden in dark regions.",
        "preview_b64": _encode_preview(negative),
    }


def contrast_stretching(gray: np.ndarray, low_pct: float = 2, high_pct: float = 98) -> Tuple[np.ndarray, Dict]:
    """
    Contrast Stretching (Min-Max Normalization with percentile clipping).
    Maps intensity range [r_low, r_high] → [0, 255] using:
      s = ((r - r_low) / (r_high - r_low)) * 255

    Uses percentile-based clipping to avoid outlier sensitivity.
    """
    r_low = np.percentile(gray, low_pct)
    r_high = np.percentile(gray, high_pct)

    if r_high <= r_low:
        r_high = r_low + 1  # prevent division by zero

    stretched = np.clip((gray.astype(np.float64) - r_low) / (r_high - r_low) * 255, 0, 255).astype(np.uint8)

    return stretched, {
        "operation": "contrast_stretching",
        "formula": "s = ((r - r_low) / (r_high - r_low)) × 255",
        "r_low": round(float(r_low), 2),
        "r_high": round(float(r_high), 2),
        "percentiles": {"low": low_pct, "high": high_pct},
        "original_range": [int(np.min(gray)), int(np.max(gray))],
        "stretched_range": [int(np.min(stretched)), int(np.max(stretched))],
        "description": "Expands the dynamic range of pixel intensities to improve visibility.",
        "preview_b64": _encode_preview(stretched),
    }


def global_histogram_equalization(gray: np.ndarray) -> Tuple[np.ndarray, Dict]:
    """
    Global Histogram Equalization.
    Redistributes pixel intensities to achieve a uniform histogram,
    maximizing the contrast across the entire image.
    """
    equalized = cv2.equalizeHist(gray)

    return equalized, {
        "operation": "global_histogram_equalization",
        "description": "Flattens the histogram to uniform distribution for maximum global contrast.",
        "before_mean": round(float(np.mean(gray)), 2),
        "after_mean": round(float(np.mean(equalized)), 2),
        "before_std": round(float(np.std(gray)), 2),
        "after_std": round(float(np.std(equalized)), 2),
        "preview_b64": _encode_preview(equalized),
    }


def clahe_enhancement(gray: np.ndarray, clip_limit: float = 3.0,
                       grid_size: Tuple[int, int] = (8, 8)) -> Tuple[np.ndarray, Dict]:
    """
    CLAHE — Contrast Limited Adaptive Histogram Equalization.
    Performs localized histogram equalization on tiles to enhance contrast
    without over-amplifying noise. Superior to global equalization for
    images with varying illumination (common in palm photography).
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
    enhanced = clahe.apply(gray)

    return enhanced, {
        "operation": "clahe",
        "clip_limit": clip_limit,
        "grid_size": list(grid_size),
        "description": "Localized histogram equalization that adapts to regional contrast.",
        "before_mean": round(float(np.mean(gray)), 2),
        "after_mean": round(float(np.mean(enhanced)), 2),
        "before_std": round(float(np.std(gray)), 2),
        "after_std": round(float(np.std(enhanced)), 2),
        "preview_b64": _encode_preview(enhanced),
    }


def gray_level_slicing(gray: np.ndarray, low: int = 80, high: int = 180,
                        preserve_background: bool = True) -> Tuple[np.ndarray, Dict]:
    """
    Gray-Level Slicing.
    Highlights a specific intensity range [low, high] that typically
    contains palm line features.
    - With background preservation: keeps all intensities, boosts target range
    - Without: binary output (target range = 255, rest = 0)
    """
    if preserve_background:
        sliced = gray.copy()
        mask = (gray >= low) & (gray <= high)
        sliced[mask] = 255
    else:
        sliced = np.zeros_like(gray)
        sliced[(gray >= low) & (gray <= high)] = 255

    target_pixels = int(np.sum((gray >= low) & (gray <= high)))
    total_pixels = gray.size

    return sliced, {
        "operation": "gray_level_slicing",
        "range": [low, high],
        "preserve_background": preserve_background,
        "target_pixel_count": target_pixels,
        "target_pixel_pct": round(target_pixels / total_pixels * 100, 2),
        "description": f"Highlights intensities in [{low}, {high}] to isolate palm line features.",
        "preview_b64": _encode_preview(sliced),
    }


def bit_plane_slicing(gray: np.ndarray) -> Tuple[List[np.ndarray], Dict]:
    """
    Bit-Plane Slicing.
    Decomposes the image into 8 bit planes (0-7).
    Higher bit planes (6, 7) capture major structural features like palm lines.
    Lower bit planes (0-2) contain noise and fine texture.
    """
    planes = []
    plane_previews = []

    for i in range(8):
        plane = ((gray >> i) & 1) * 255
        planes.append(plane.astype(np.uint8))
        plane_previews.append({
            "bit": i,
            "label": f"Bit {i}" + (" (MSB — structure)" if i == 7 else (" (LSB — noise)" if i == 0 else "")),
            "nonzero_pct": round(float(np.count_nonzero(plane)) / plane.size * 100, 2),
            "preview_b64": _encode_preview(plane.astype(np.uint8)),
        })

    # Reconstruct from top 3 bit planes (structural features)
    reconstructed = np.zeros_like(gray)
    for i in range(5, 8):
        reconstructed |= ((gray >> i) & 1) << i
    
    plane_previews.append({
        "bit": -1,
        "label": "Reconstructed (bits 5-7)",
        "nonzero_pct": round(float(np.count_nonzero(reconstructed)) / reconstructed.size * 100, 2),
        "preview_b64": _encode_preview(reconstructed),
    })

    return planes, {
        "operation": "bit_plane_slicing",
        "num_planes": 8,
        "description": "Decomposes image into 8 bit planes. Higher planes capture palm line structure.",
        "planes": plane_previews,
    }


# ── Adaptive Enhancement Combiner ──────────────────────────

def _assess_image_quality(gray: np.ndarray) -> Dict:
    """Assess image characteristics to determine optimal enhancement strategy."""
    mean_brightness = float(np.mean(gray))
    std_dev = float(np.std(gray))
    dynamic_range = int(np.max(gray)) - int(np.min(gray))

    # Histogram analysis for skewness
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    hist_norm = hist / hist.sum()
    mean_hist = np.sum(np.arange(256) * hist_norm)
    var_hist = np.sum(((np.arange(256) - mean_hist) ** 2) * hist_norm)
    skewness = np.sum(((np.arange(256) - mean_hist) ** 3) * hist_norm) / (var_hist ** 1.5 + 1e-10)

    return {
        "mean_brightness": mean_brightness,
        "std_dev": std_dev,
        "dynamic_range": dynamic_range,
        "skewness": float(skewness),
        "is_dark": mean_brightness < 80,
        "is_bright": mean_brightness > 200,
        "is_low_contrast": std_dev < 40,
        "is_narrow_range": dynamic_range < 100,
    }


def adaptive_enhance(gray: np.ndarray) -> Tuple[np.ndarray, Dict]:
    """
    Adaptively selects and combines enhancement operations based on
    the image's quality characteristics.

    Strategy:
      - Dark image → contrast stretching + CLAHE
      - Low contrast → global histogram eq + contrast stretching
      - Narrow dynamic range → contrast stretching
      - Normal → CLAHE only (preserves local detail)
    """
    quality = _assess_image_quality(gray)
    applied_ops = []
    result = gray.copy()

    if quality["is_dark"] or quality["is_bright"]:
        result, meta = contrast_stretching(result)
        applied_ops.append("contrast_stretching")

    if quality["is_low_contrast"]:
        result, meta = global_histogram_equalization(result)
        applied_ops.append("global_histogram_equalization")
    
    if quality["is_narrow_range"] and "contrast_stretching" not in applied_ops:
        result, meta = contrast_stretching(result)
        applied_ops.append("contrast_stretching")

    # Always apply CLAHE as final step for local detail enhancement
    result, meta = clahe_enhancement(result, clip_limit=2.5)
    applied_ops.append("clahe")

    return result, {
        "operation": "adaptive_enhance",
        "quality_assessment": quality,
        "applied_operations": applied_ops,
        "description": f"Applied {len(applied_ops)} enhancement(s) based on image characteristics.",
        "preview_b64": _encode_preview(result),
    }


def run_all_enhancements(gray: np.ndarray) -> Dict:
    """
    Run all enhancement operations independently and return results.
    Also runs adaptive enhancement as the recommended output.
    """
    results = {}

    # Individual operations
    _, results["negative"] = image_negative(gray)
    _, results["contrast_stretching"] = contrast_stretching(gray)
    _, results["global_histogram_eq"] = global_histogram_equalization(gray)
    _, results["clahe"] = clahe_enhancement(gray)
    _, results["gray_level_slicing"] = gray_level_slicing(gray)
    _, results["bit_plane_slicing"] = bit_plane_slicing(gray)

    # Adaptive combination
    enhanced, adaptive_meta = adaptive_enhance(gray)
    results["adaptive"] = adaptive_meta

    # Original for comparison
    results["original"] = {
        "operation": "original",
        "preview_b64": _encode_preview(gray),
        "description": "Original grayscale image before enhancement.",
    }

    return {
        "enhancements": results,
        "recommended": "adaptive",
        "enhanced_image": enhanced,
    }
