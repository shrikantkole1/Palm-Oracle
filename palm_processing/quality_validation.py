"""
Phase 1 — Image Quality Validation Module
==========================================
Evaluates uploaded palm images for:
  - Blur (Laplacian variance)
  - Exposure (brightness histogram analysis)
  - Contrast (pixel distribution spread)
  - Framing (palm region occupies sufficient image area)

Returns quality metrics + pass/fail with corrective feedback.
"""

import cv2
import numpy as np
from typing import Dict, Tuple


# ── Thresholds ──────────────────────────────────────────────
BLUR_THRESHOLD = 100.0          # Laplacian variance below this → blurry
BRIGHTNESS_LOW = 40             # Mean brightness below → underexposed
BRIGHTNESS_HIGH = 220           # Mean brightness above → overexposed
CONTRAST_THRESHOLD = 50.0       # Std dev of pixel intensities below → low contrast
FRAMING_MIN_RATIO = 0.15        # Palm must occupy ≥15% of image area
FRAMING_IDEAL_RATIO = 0.30      # Ideal: ≥30% of image area


def evaluate_blur(gray: np.ndarray) -> Dict:
    """
    Blur Detection using Laplacian Variance.
    The Laplacian operator highlights regions of rapid intensity change.
    A well-focused image has high variance; a blurry one has low variance.
    """
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    variance = float(laplacian.var())
    passed = variance >= BLUR_THRESHOLD

    feedback = None
    if not passed:
        if variance < BLUR_THRESHOLD * 0.3:
            feedback = "Image is very blurry. Hold your hand steady and ensure the camera is focused."
        else:
            feedback = "Image is slightly blurry. Try holding your hand more still or improving focus."

    return {
        "metric": "blur",
        "laplacian_variance": round(variance, 2),
        "threshold": BLUR_THRESHOLD,
        "passed": passed,
        "label": "Sharp" if passed else "Blurry",
        "score": min(100, round((variance / BLUR_THRESHOLD) * 100)),
        "feedback": feedback
    }


def evaluate_exposure(gray: np.ndarray) -> Dict:
    """
    Exposure Analysis using Brightness Histograms.
    Computes the mean pixel intensity and histogram distribution to detect
    underexposed (too dark) or overexposed (too bright) images.
    """
    mean_brightness = float(np.mean(gray))
    histogram = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()

    # Check what % of pixels are in extreme ranges
    dark_pixels = float(np.sum(histogram[:30]) / gray.size * 100)
    bright_pixels = float(np.sum(histogram[230:]) / gray.size * 100)

    is_underexposed = mean_brightness < BRIGHTNESS_LOW
    is_overexposed = mean_brightness > BRIGHTNESS_HIGH
    passed = not is_underexposed and not is_overexposed

    if is_underexposed:
        label = "Underexposed"
        feedback = "Image is too dark. Move to a well-lit area or turn on a light."
    elif is_overexposed:
        label = "Overexposed"
        feedback = "Image is too bright. Reduce direct light or move away from the light source."
    else:
        label = "Well-exposed"
        feedback = None

    # Score: 100 when mean is at ideal (~130), drops toward extremes
    ideal = 130.0
    deviation = abs(mean_brightness - ideal)
    score = max(0, min(100, round(100 - (deviation / ideal) * 100)))

    return {
        "metric": "exposure",
        "mean_brightness": round(mean_brightness, 2),
        "dark_pixel_pct": round(dark_pixels, 2),
        "bright_pixel_pct": round(bright_pixels, 2),
        "threshold_low": BRIGHTNESS_LOW,
        "threshold_high": BRIGHTNESS_HIGH,
        "passed": passed,
        "label": label,
        "score": score,
        "histogram_bins": histogram.tolist(),
        "feedback": feedback
    }


def evaluate_contrast(gray: np.ndarray) -> Dict:
    """
    Contrast Quality using Pixel Distribution Analysis.
    Measures the standard deviation of pixel intensities.
    High std dev = good contrast; low std dev = flat/washed-out image.
    Also computes the dynamic range (max - min pixel value).
    """
    std_dev = float(np.std(gray))
    dynamic_range = int(np.max(gray)) - int(np.min(gray))
    passed = std_dev >= CONTRAST_THRESHOLD

    feedback = None
    if not passed:
        feedback = "Image has low contrast. Try adjusting lighting so the palm lines are more visible."

    score = min(100, round((std_dev / CONTRAST_THRESHOLD) * 100))

    return {
        "metric": "contrast",
        "std_deviation": round(std_dev, 2),
        "dynamic_range": dynamic_range,
        "threshold": CONTRAST_THRESHOLD,
        "passed": passed,
        "label": "Good contrast" if passed else "Low contrast",
        "score": score,
        "feedback": feedback
    }


def evaluate_framing(image: np.ndarray) -> Dict:
    """
    Framing Validation to ensure the palm occupies sufficient image space.
    Uses HSV skin-color segmentation to detect the palm region,
    then measures what fraction of the total image area it covers.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Skin color detection in HSV space — broad range for diverse skin tones
    lower_skin1 = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin1 = np.array([25, 255, 255], dtype=np.uint8)
    lower_skin2 = np.array([160, 20, 70], dtype=np.uint8)
    upper_skin2 = np.array([180, 255, 255], dtype=np.uint8)

    mask1 = cv2.inRange(hsv, lower_skin1, upper_skin1)
    mask2 = cv2.inRange(hsv, lower_skin2, upper_skin2)
    skin_mask = cv2.bitwise_or(mask1, mask2)

    # Clean up the mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel)
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)

    skin_pixels = int(cv2.countNonZero(skin_mask))
    total_pixels = image.shape[0] * image.shape[1]
    ratio = skin_pixels / total_pixels if total_pixels > 0 else 0

    passed = ratio >= FRAMING_MIN_RATIO

    if not passed:
        if ratio < 0.05:
            feedback = "No palm detected in image. Please position your hand clearly in the frame."
        else:
            feedback = "Palm is too small in the frame. Move your hand closer to the camera."
    elif ratio < FRAMING_IDEAL_RATIO:
        feedback = "Palm detected but could be larger. Move your hand slightly closer for better results."
    else:
        feedback = None

    score = min(100, round((ratio / FRAMING_IDEAL_RATIO) * 100))

    return {
        "metric": "framing",
        "skin_pixel_count": skin_pixels,
        "total_pixels": total_pixels,
        "palm_area_ratio": round(ratio, 4),
        "min_threshold": FRAMING_MIN_RATIO,
        "ideal_threshold": FRAMING_IDEAL_RATIO,
        "passed": passed,
        "label": "Well-framed" if ratio >= FRAMING_IDEAL_RATIO else ("Acceptable" if passed else "Poor framing"),
        "score": score,
        "feedback": feedback
    }


def validate_image_quality(image: np.ndarray) -> Dict:
    """
    Master validation function.
    Runs all quality checks and returns an aggregate result.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    blur = evaluate_blur(gray)
    exposure = evaluate_exposure(gray)
    contrast = evaluate_contrast(gray)
    framing = evaluate_framing(image)

    checks = [blur, exposure, contrast, framing]
    all_passed = all(c["passed"] for c in checks)
    overall_score = round(sum(c["score"] for c in checks) / len(checks))

    # Collect all feedback messages
    feedback_messages = [c["feedback"] for c in checks if c["feedback"]]

    return {
        "passed": all_passed,
        "overall_score": overall_score,
        "overall_label": "Excellent" if overall_score >= 80 else ("Good" if overall_score >= 60 else ("Fair" if overall_score >= 40 else "Poor")),
        "checks": {
            "blur": blur,
            "exposure": exposure,
            "contrast": contrast,
            "framing": framing,
        },
        "feedback": feedback_messages,
        "recommendation": "Image quality is sufficient for analysis." if all_passed else "Please address the issues above and re-upload for best results."
    }
