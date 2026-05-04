"""
Phase 1 — Color Space Analysis Module
======================================
Supports all required color representations from syllabus:
  - RGB (original)
  - HSV (Hue, Saturation, Value)
  - YUV (Luminance + Chrominance)
  - YCbCr (Digital luminance + chrominance)

Dynamically evaluates which color space provides the best palm-skin
separation under current lighting conditions using skin-mask quality metrics.
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple
import base64


def convert_to_color_spaces(image: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Convert the BGR input image into all required color space representations.
    Returns a dictionary mapping color space name → converted image.
    """
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV)
    ycbcr = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)

    return {
        "RGB": rgb,
        "HSV": hsv,
        "YUV": yuv,
        "YCbCr": ycbcr,
    }


def _skin_mask_hsv(hsv: np.ndarray) -> np.ndarray:
    """Skin detection in HSV color space."""
    lower1 = np.array([0, 30, 60], dtype=np.uint8)
    upper1 = np.array([25, 255, 255], dtype=np.uint8)
    lower2 = np.array([160, 30, 60], dtype=np.uint8)
    upper2 = np.array([180, 255, 255], dtype=np.uint8)
    mask1 = cv2.inRange(hsv, lower1, upper1)
    mask2 = cv2.inRange(hsv, lower2, upper2)
    return cv2.bitwise_or(mask1, mask2)


def _skin_mask_ycbcr(ycbcr: np.ndarray) -> np.ndarray:
    """Skin detection in YCbCr color space (ITU-R BT.601)."""
    lower = np.array([0, 133, 77], dtype=np.uint8)
    upper = np.array([255, 173, 127], dtype=np.uint8)
    return cv2.inRange(ycbcr, lower, upper)


def _skin_mask_yuv(yuv: np.ndarray) -> np.ndarray:
    """Skin detection in YUV color space."""
    lower = np.array([0, 85, 100], dtype=np.uint8)
    upper = np.array([255, 135, 145], dtype=np.uint8)
    return cv2.inRange(yuv, lower, upper)


def _skin_mask_rgb(rgb: np.ndarray) -> np.ndarray:
    """Skin detection in RGB color space using rule-based approach."""
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    mask = (
        (r > 95) & (g > 40) & (b > 20) &
        (np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b) > 15) &
        (np.abs(r.astype(int) - g.astype(int)) > 15) &
        (r > g) & (r > b)
    )
    return (mask.astype(np.uint8) * 255)


def _evaluate_mask_quality(mask: np.ndarray) -> Dict:
    """
    Evaluate the quality of a skin segmentation mask.
    Metrics:
      - coverage: fraction of image covered by detected skin
      - compactness: how compact/connected the detected region is
      - edge_smoothness: how smooth the mask boundary is (fewer jagged edges = better)
    """
    total_pixels = mask.shape[0] * mask.shape[1]
    skin_pixels = int(cv2.countNonZero(mask))
    coverage = skin_pixels / total_pixels if total_pixels > 0 else 0

    # Morphological cleanup for compactness analysis
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)

    # Find contours to assess compactness
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    compactness = 0.0
    largest_area = 0
    if contours:
        largest = max(contours, key=cv2.contourArea)
        largest_area = cv2.contourArea(largest)
        perimeter = cv2.arcLength(largest, True)
        if perimeter > 0:
            # Isoperimetric quotient: 4π * area / perimeter²  (1.0 = perfect circle)
            compactness = (4 * np.pi * largest_area) / (perimeter ** 2)

    # Edge smoothness: ratio of cleaned skin pixels to raw skin pixels
    cleaned_pixels = int(cv2.countNonZero(cleaned))
    edge_smoothness = cleaned_pixels / skin_pixels if skin_pixels > 0 else 0

    # Combined quality score (weighted)
    # Ideal coverage for palm: 15%-50% of image
    coverage_score = 0
    if 0.15 <= coverage <= 0.50:
        coverage_score = 100
    elif 0.10 <= coverage < 0.15 or 0.50 < coverage <= 0.60:
        coverage_score = 70
    elif coverage > 0.05:
        coverage_score = 40
    else:
        coverage_score = 10

    quality_score = round(
        coverage_score * 0.4 +
        compactness * 100 * 0.35 +
        edge_smoothness * 100 * 0.25
    )

    return {
        "coverage": round(coverage, 4),
        "compactness": round(compactness, 4),
        "edge_smoothness": round(edge_smoothness, 4),
        "largest_region_area": largest_area,
        "num_regions": len(contours),
        "quality_score": min(100, quality_score),
    }


def evaluate_color_spaces(image: np.ndarray) -> Dict:
    """
    Convert image to all color spaces, generate skin masks for each,
    and evaluate which provides the best palm-skin separation.
    """
    color_spaces = convert_to_color_spaces(image)

    # Generate skin masks per color space
    masks = {
        "HSV": _skin_mask_hsv(color_spaces["HSV"]),
        "YCbCr": _skin_mask_ycbcr(color_spaces["YCbCr"]),
        "YUV": _skin_mask_yuv(color_spaces["YUV"]),
        "RGB": _skin_mask_rgb(color_spaces["RGB"]),
    }

    # Evaluate each mask
    evaluations = {}
    for name, mask in masks.items():
        evaluations[name] = _evaluate_mask_quality(mask)

    # Select the best color space
    best_name = max(evaluations, key=lambda k: evaluations[k]["quality_score"])

    return {
        "evaluations": evaluations,
        "best_color_space": best_name,
        "best_score": evaluations[best_name]["quality_score"],
        "recommendation": f"{best_name} provides the best skin separation under current lighting conditions.",
    }


def get_channel_previews(image: np.ndarray) -> Dict[str, List]:
    """
    Generate individual channel data for each color space.
    Returns base64-encoded channel images for frontend visualization.
    """
    color_spaces = convert_to_color_spaces(image)
    channel_names = {
        "RGB": ["Red", "Green", "Blue"],
        "HSV": ["Hue", "Saturation", "Value"],
        "YUV": ["Y (Luma)", "U (Cb)", "V (Cr)"],
        "YCbCr": ["Y (Luma)", "Cr", "Cb"],
    }

    previews = {}
    for cs_name, cs_image in color_spaces.items():
        channels = cv2.split(cs_image)
        names = channel_names.get(cs_name, ["Ch0", "Ch1", "Ch2"])
        channel_data = []
        for i, (ch, ch_name) in enumerate(zip(channels, names)):
            _, buf = cv2.imencode(".jpg", ch, [cv2.IMWRITE_JPEG_QUALITY, 80])
            b64 = base64.b64encode(buf).decode("utf-8")
            channel_data.append({
                "name": ch_name,
                "mean": round(float(np.mean(ch)), 2),
                "std": round(float(np.std(ch)), 2),
                "preview_b64": b64,
            })
        previews[cs_name] = channel_data

    return previews
