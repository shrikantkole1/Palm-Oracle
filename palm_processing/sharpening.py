"""
Phase 2 — Image Sharpening Engine
===================================
Implements spatial-domain sharpening techniques to make
palm lines more visible for downstream feature extraction:
  - Laplacian Operator (2nd derivative edge enhancement)
  - Sobel Operators (1st derivative, directional)
  - High-Pass Spatial Filter (unsharp masking)
  - Combined adaptive sharpening
"""

import cv2
import numpy as np
import base64
from typing import Dict, Tuple


def _encode_preview(image: np.ndarray, quality: int = 80) -> str:
    _, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf).decode("utf-8")


def _normalize_to_uint8(img: np.ndarray) -> np.ndarray:
    """Normalize float/int image to 0-255 uint8 range."""
    mn, mx = img.min(), img.max()
    if mx - mn == 0:
        return np.zeros_like(img, dtype=np.uint8)
    return ((img - mn) / (mx - mn) * 255).astype(np.uint8)


# ── Laplacian Sharpening ───────────────────────────────────

def laplacian_sharpen(gray: np.ndarray, alpha: float = 0.7) -> Tuple[np.ndarray, Dict]:
    """
    Laplacian Operator — 2nd derivative edge enhancement.
    ∇²f = ∂²f/∂x² + ∂²f/∂y²
    
    The Laplacian detects rapid intensity changes (edges).
    Sharpened image = original - α × Laplacian, boosting edges.
    """
    laplacian = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    laplacian_abs = _normalize_to_uint8(np.abs(laplacian))
    
    sharpened = gray.astype(np.float64) - alpha * laplacian
    sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)

    return sharpened, {
        "method": "laplacian",
        "alpha": alpha,
        "kernel": "3×3 Laplacian",
        "formula": "g(x,y) = f(x,y) − α·∇²f(x,y)",
        "description": "2nd-order derivative enhances all edges regardless of direction.",
        "edge_map_b64": _encode_preview(laplacian_abs),
        "preview_b64": _encode_preview(sharpened),
    }


# ── Sobel Sharpening ──────────────────────────────────────

def sobel_sharpen(gray: np.ndarray, alpha: float = 0.5) -> Tuple[np.ndarray, Dict]:
    """
    Sobel Operators — 1st derivative, directional edge detection.
    Gx = Sobel in X direction (vertical edges)
    Gy = Sobel in Y direction (horizontal edges)
    Gradient Magnitude = √(Gx² + Gy²)
    
    Sharpened = original + α × gradient magnitude.
    """
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
    magnitude_norm = _normalize_to_uint8(magnitude)

    sobel_x_vis = _normalize_to_uint8(np.abs(sobel_x))
    sobel_y_vis = _normalize_to_uint8(np.abs(sobel_y))

    sharpened = gray.astype(np.float64) + alpha * (magnitude / magnitude.max() * 128)
    sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)

    return sharpened, {
        "method": "sobel",
        "alpha": alpha,
        "kernel": "3×3 Sobel (X and Y)",
        "formula": "G = √(Gx² + Gy²), g = f + α·G",
        "description": "Directional 1st-order derivatives detect horizontal and vertical palm lines.",
        "sobel_x_b64": _encode_preview(sobel_x_vis),
        "sobel_y_b64": _encode_preview(sobel_y_vis),
        "gradient_magnitude_b64": _encode_preview(magnitude_norm),
        "preview_b64": _encode_preview(sharpened),
    }


# ── High-Pass Filter / Unsharp Masking ──────────────────────

def highpass_sharpen(gray: np.ndarray, sigma: float = 3.0,
                      strength: float = 1.5) -> Tuple[np.ndarray, Dict]:
    """
    High-Pass Spatial Filter (Unsharp Masking).
    1. Create blurred version (low-pass)
    2. High-pass = original - low-pass
    3. Sharpened = original + strength × high-pass
    
    This amplifies high-frequency components (edges, fine lines).
    """
    blurred = cv2.GaussianBlur(gray, (0, 0), sigma)
    highpass = gray.astype(np.float64) - blurred.astype(np.float64)
    highpass_vis = _normalize_to_uint8(highpass + 128)  # shift for visibility

    sharpened = gray.astype(np.float64) + strength * highpass
    sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)

    return sharpened, {
        "method": "highpass_unsharp",
        "sigma": sigma,
        "strength": strength,
        "formula": "HP = f - G(f, σ), g = f + k·HP",
        "description": "Unsharp masking amplifies high-frequency detail (palm lines, ridges).",
        "highpass_map_b64": _encode_preview(highpass_vis),
        "preview_b64": _encode_preview(sharpened),
    }


# ── Adaptive Combined Sharpening ────────────────────────────

def adaptive_sharpen(gray: np.ndarray) -> Tuple[np.ndarray, Dict]:
    """
    Adaptively combines sharpening methods based on image content.
    
    Strategy:
      1. Laplacian for overall edge enhancement
      2. Unsharp masking for fine detail amplification
      3. Blend both for optimal palm line visibility
    """
    # Step 1: Mild Laplacian
    lap_sharp, _ = laplacian_sharpen(gray, alpha=0.4)
    
    # Step 2: Unsharp masking on Laplacian-enhanced result
    final, _ = highpass_sharpen(lap_sharp, sigma=2.0, strength=1.0)

    return final, {
        "method": "adaptive_combined",
        "steps": ["laplacian(α=0.4)", "unsharp_mask(σ=2.0, k=1.0)"],
        "description": "Two-stage sharpening: Laplacian edge boost + unsharp mask for fine detail.",
        "preview_b64": _encode_preview(final),
    }


def run_all_sharpening(gray: np.ndarray) -> Dict:
    """
    Run all sharpening operations independently and return results.
    """
    results = {}

    _, results["laplacian"] = laplacian_sharpen(gray)
    _, results["sobel"] = sobel_sharpen(gray)
    _, results["highpass"] = highpass_sharpen(gray)

    sharpened, adaptive_meta = adaptive_sharpen(gray)
    results["adaptive"] = adaptive_meta

    results["original"] = {
        "method": "original",
        "preview_b64": _encode_preview(gray),
        "description": "Original image before sharpening.",
    }

    return {
        "sharpening": results,
        "recommended": "adaptive_combined",
        "sharpened_image": sharpened,
    }
