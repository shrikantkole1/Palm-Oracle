"""
Phase 2 — Noise Reduction & Filtering Engine
=============================================
Implements spatial domain filtering techniques:
  - Mean (Average) Filtering
  - Gaussian Smoothing
  - Low-Pass Filtering (Box / Butterworth-like)
  - Median Filtering

Includes automatic noise characterization and filter selection
to optimize denoising for each uploaded palm image.
"""

import cv2
import numpy as np
import base64
from typing import Dict, Tuple


def _encode_preview(image: np.ndarray, quality: int = 80) -> str:
    _, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf).decode("utf-8")


# ── Noise Characterization ─────────────────────────────────

def characterize_noise(gray: np.ndarray) -> Dict:
    """
    Analyze the noise characteristics of the image to guide filter selection.

    Metrics:
      - estimated_noise_sigma: estimated noise standard deviation (MAD method)
      - noise_type: 'gaussian', 'salt_pepper', 'uniform', or 'low'
      - noise_level: 'low', 'moderate', 'high'
      - snr_estimate: approximate signal-to-noise ratio
    """
    # Estimate noise sigma using Median Absolute Deviation on Laplacian
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    noise_sigma = float(np.median(np.abs(laplacian)) * 1.4826 / np.sqrt(2))

    # Detect salt-and-pepper noise: count extreme pixels
    total = gray.size
    salt = int(np.sum(gray == 255))
    pepper = int(np.sum(gray == 0))
    sp_ratio = (salt + pepper) / total

    # Classify noise type
    if sp_ratio > 0.02:
        noise_type = "salt_pepper"
    elif noise_sigma > 15:
        noise_type = "gaussian"
    elif noise_sigma > 5:
        noise_type = "uniform"
    else:
        noise_type = "low"

    # Noise level classification
    if noise_sigma < 5:
        noise_level = "low"
    elif noise_sigma < 20:
        noise_level = "moderate"
    else:
        noise_level = "high"

    # Signal-to-noise ratio estimate
    signal_power = float(np.var(gray))
    snr = 10 * np.log10(signal_power / (noise_sigma ** 2 + 1e-10)) if noise_sigma > 0 else 99.0

    return {
        "estimated_noise_sigma": round(noise_sigma, 3),
        "noise_type": noise_type,
        "noise_level": noise_level,
        "salt_pepper_ratio": round(sp_ratio, 5),
        "snr_db": round(float(snr), 2),
    }


# ── Individual Filters ──────────────────────────────────────

def mean_filter(gray: np.ndarray, kernel_size: int = 5) -> Tuple[np.ndarray, Dict]:
    """
    Mean (Average) Filter.
    Replaces each pixel with the arithmetic mean of its neighborhood.
    Simple and fast but blurs edges — suitable for uniform noise reduction.
    
    Kernel: All 1s divided by kernel_size².
    """
    kernel = np.ones((kernel_size, kernel_size), np.float32) / (kernel_size ** 2)
    filtered = cv2.filter2D(gray, -1, kernel)

    return filtered, {
        "filter": "mean",
        "kernel_size": kernel_size,
        "formula": f"Mean of {kernel_size}×{kernel_size} neighborhood",
        "description": "Smooths noise by averaging neighboring pixels. May blur edges.",
        "preview_b64": _encode_preview(filtered),
    }


def gaussian_filter(gray: np.ndarray, kernel_size: int = 5,
                     sigma: float = 0) -> Tuple[np.ndarray, Dict]:
    """
    Gaussian Smoothing Filter.
    Applies a Gaussian-weighted average, giving more weight to nearby pixels.
    Better edge preservation than mean filter. Sigma controls spread.
    If sigma = 0, OpenCV computes it from kernel size.
    """
    filtered = cv2.GaussianBlur(gray, (kernel_size, kernel_size), sigma)
    effective_sigma = sigma if sigma > 0 else 0.3 * ((kernel_size - 1) * 0.5 - 1) + 0.8

    return filtered, {
        "filter": "gaussian",
        "kernel_size": kernel_size,
        "sigma": round(effective_sigma, 3),
        "formula": f"G(x,y) = (1/2πσ²)·exp(-(x²+y²)/2σ²), σ={round(effective_sigma, 2)}",
        "description": "Weighted smoothing with Gaussian kernel for natural-looking denoising.",
        "preview_b64": _encode_preview(filtered),
    }


def lowpass_filter(gray: np.ndarray, cutoff: int = 30) -> Tuple[np.ndarray, Dict]:
    """
    Low-Pass Filter (Frequency Domain Approximation).
    Uses a large box kernel to suppress high-frequency noise components.
    Approximates an ideal low-pass filter in the spatial domain.
    """
    # Use a normalized box filter as spatial low-pass
    ksize = max(3, cutoff // 2 * 2 + 1)  # ensure odd
    filtered = cv2.blur(gray, (ksize, ksize))

    return filtered, {
        "filter": "lowpass",
        "kernel_size": ksize,
        "cutoff_param": cutoff,
        "description": "Suppresses high-frequency content (noise/edges) via spatial averaging.",
        "preview_b64": _encode_preview(filtered),
    }


def median_filter(gray: np.ndarray, kernel_size: int = 5) -> Tuple[np.ndarray, Dict]:
    """
    Median Filter.
    Replaces each pixel with the median of its neighborhood.
    Excellent for salt-and-pepper noise while preserving edges —
    ideal for palm images with impulse noise from sensors.
    """
    filtered = cv2.medianBlur(gray, kernel_size)

    return filtered, {
        "filter": "median",
        "kernel_size": kernel_size,
        "description": "Non-linear filter ideal for salt-and-pepper noise. Preserves edges well.",
        "preview_b64": _encode_preview(filtered),
    }


# ── Automatic Filter Selection ──────────────────────────────

def auto_select_filter(gray: np.ndarray) -> Tuple[np.ndarray, Dict]:
    """
    Automatically selects the best filter based on detected noise characteristics.
    
    Strategy:
      - Salt & pepper noise → Median filter (best for impulse noise)
      - Gaussian noise (high) → Gaussian blur with larger kernel
      - Gaussian noise (moderate) → Gaussian blur with moderate kernel
      - Uniform / low noise → Light Gaussian (preserve detail)
    """
    noise = characterize_noise(gray)
    
    if noise["noise_type"] == "salt_pepper":
        filtered, meta = median_filter(gray, kernel_size=5)
        selected = "median"
        reason = "Salt-and-pepper noise detected — median filter preserves edges while removing impulse noise."
    elif noise["noise_type"] == "gaussian" and noise["noise_level"] == "high":
        filtered, meta = gaussian_filter(gray, kernel_size=7, sigma=2.0)
        selected = "gaussian"
        reason = "High Gaussian noise — using larger kernel (7×7) with σ=2.0 for strong smoothing."
    elif noise["noise_type"] == "gaussian":
        filtered, meta = gaussian_filter(gray, kernel_size=5, sigma=1.0)
        selected = "gaussian"
        reason = "Moderate Gaussian noise — using 5×5 kernel with σ=1.0 for balanced denoising."
    else:
        filtered, meta = gaussian_filter(gray, kernel_size=3, sigma=0.5)
        selected = "gaussian_light"
        reason = "Low noise detected — using minimal Gaussian smoothing to preserve maximum detail."

    return filtered, {
        "filter": "auto_selected",
        "selected_filter": selected,
        "reason": reason,
        "noise_analysis": noise,
        **meta,
    }


def run_all_filters(gray: np.ndarray) -> Dict:
    """
    Run all filtering operations independently and return results with previews.
    Also runs automatic filter selection as the recommended output.
    """
    results = {}

    # Noise characterization
    noise_info = characterize_noise(gray)
    results["noise_analysis"] = noise_info

    # Individual filters
    _, results["mean"] = mean_filter(gray)
    _, results["gaussian"] = gaussian_filter(gray)
    _, results["lowpass"] = lowpass_filter(gray)
    _, results["median"] = median_filter(gray)

    # Auto-selected best filter
    filtered, auto_meta = auto_select_filter(gray)
    results["auto_selected"] = auto_meta

    # Original for comparison
    results["original"] = {
        "filter": "original",
        "preview_b64": _encode_preview(gray),
        "description": "Original image before filtering.",
    }

    return {
        "filters": results,
        "recommended": results["auto_selected"]["selected_filter"],
        "filtered_image": filtered,
    }
