"""
Phase 2 — Segmentation Engine
===============================
Implements all segmentation techniques from Unit 3:
  - Global Thresholding
  - Adaptive Thresholding
  - Otsu Thresholding
  - Edge-based Segmentation (Canny, Sobel, Prewitt)
  - Region-based Segmentation (Watershed)
  - Morphological Operations (Erosion, Dilation, Opening, Closing)
  - Final palm isolation combining all methods
"""

import cv2
import numpy as np
import base64
from typing import Dict, Tuple, List


def _encode_preview(image: np.ndarray, quality: int = 80) -> str:
    _, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf).decode("utf-8")


def _normalize_to_uint8(img: np.ndarray) -> np.ndarray:
    mn, mx = img.min(), img.max()
    if mx - mn == 0:
        return np.zeros_like(img, dtype=np.uint8)
    return ((img - mn) / (mx - mn) * 255).astype(np.uint8)


# ══════════════════════════════════════════════════════════
# THRESHOLDING METHODS
# ══════════════════════════════════════════════════════════

def global_thresholding(gray: np.ndarray, threshold: int = 127) -> Tuple[np.ndarray, Dict]:
    """
    Global (Fixed) Thresholding.
    All pixels above threshold → white (palm), below → black (background).
    Simple but fails under non-uniform illumination.
    """
    _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

    foreground_pct = round(float(np.count_nonzero(binary)) / binary.size * 100, 2)

    return binary, {
        "method": "global_threshold",
        "threshold_value": threshold,
        "formula": f"B(x,y) = 255 if f(x,y) > {threshold}, else 0",
        "foreground_pct": foreground_pct,
        "description": "Fixed threshold — simple binary segmentation.",
        "preview_b64": _encode_preview(binary),
    }


def adaptive_thresholding(gray: np.ndarray, block_size: int = 35,
                           c: int = 10) -> Tuple[np.ndarray, Dict]:
    """
    Adaptive Thresholding.
    Threshold varies per pixel based on local neighborhood mean.
    T(x,y) = mean(block) - C
    
    Superior to global thresholding for palm images with
    uneven illumination across the hand surface.
    """
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, block_size, c
    )

    foreground_pct = round(float(np.count_nonzero(binary)) / binary.size * 100, 2)

    return binary, {
        "method": "adaptive_threshold",
        "block_size": block_size,
        "constant_c": c,
        "formula": f"T(x,y) = mean(N_{block_size}) − {c}",
        "foreground_pct": foreground_pct,
        "description": "Local adaptive threshold adjusts to illumination variations.",
        "preview_b64": _encode_preview(binary),
    }


def otsu_thresholding(gray: np.ndarray) -> Tuple[np.ndarray, Dict]:
    """
    Otsu's Thresholding.
    Automatically determines the optimal global threshold by minimizing
    intra-class variance (equivalently, maximizing inter-class variance).
    
    Works best on bimodal histograms (palm vs background).
    """
    otsu_value, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    foreground_pct = round(float(np.count_nonzero(binary)) / binary.size * 100, 2)

    return binary, {
        "method": "otsu_threshold",
        "computed_threshold": int(otsu_value),
        "formula": f"Otsu optimal T = {int(otsu_value)} (minimizes σ²_within)",
        "foreground_pct": foreground_pct,
        "description": "Automatic threshold selection via inter-class variance maximization.",
        "preview_b64": _encode_preview(binary),
    }


# ══════════════════════════════════════════════════════════
# EDGE-BASED SEGMENTATION
# ══════════════════════════════════════════════════════════

def canny_edges(gray: np.ndarray, low: int = 50, high: int = 150) -> Tuple[np.ndarray, Dict]:
    """
    Canny Edge Detection.
    Multi-stage algorithm: Gaussian smoothing → gradient computation →
    non-maximum suppression → hysteresis thresholding.
    
    Gold standard for palm line detection.
    """
    edges = cv2.Canny(gray, low, high)

    edge_pct = round(float(np.count_nonzero(edges)) / edges.size * 100, 2)

    return edges, {
        "method": "canny",
        "low_threshold": low,
        "high_threshold": high,
        "edge_pixel_pct": edge_pct,
        "stages": ["Gaussian smoothing", "Gradient (Sobel)", "Non-max suppression", "Hysteresis"],
        "description": "Multi-stage edge detector — optimal for palm line isolation.",
        "preview_b64": _encode_preview(edges),
    }


def sobel_edges(gray: np.ndarray) -> Tuple[np.ndarray, Dict]:
    """
    Sobel Edge Detection.
    Computes 1st-order derivatives in X and Y directions using 3×3 kernels.
    Gradient magnitude = √(Gx² + Gy²)
    """
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
    edges = _normalize_to_uint8(magnitude)

    # Threshold to binary edge map
    _, binary_edges = cv2.threshold(edges, 50, 255, cv2.THRESH_BINARY)
    edge_pct = round(float(np.count_nonzero(binary_edges)) / binary_edges.size * 100, 2)

    return edges, {
        "method": "sobel",
        "kernel": "3×3",
        "formula": "G = √(Gx² + Gy²)",
        "edge_pixel_pct": edge_pct,
        "description": "1st-order directional derivative edge detection.",
        "gradient_x_b64": _encode_preview(_normalize_to_uint8(np.abs(sobel_x))),
        "gradient_y_b64": _encode_preview(_normalize_to_uint8(np.abs(sobel_y))),
        "preview_b64": _encode_preview(edges),
    }


def prewitt_edges(gray: np.ndarray) -> Tuple[np.ndarray, Dict]:
    """
    Prewitt Edge Detection.
    Similar to Sobel but uses uniform weights in the averaging direction.
    Kernels:
      Gx = [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]]
      Gy = [[-1,-1,-1], [ 0, 0, 0], [ 1, 1, 1]]
    """
    kernel_x = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float64)
    kernel_y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float64)

    gx = cv2.filter2D(gray.astype(np.float64), cv2.CV_64F, kernel_x)
    gy = cv2.filter2D(gray.astype(np.float64), cv2.CV_64F, kernel_y)
    magnitude = np.sqrt(gx ** 2 + gy ** 2)
    edges = _normalize_to_uint8(magnitude)

    _, binary_edges = cv2.threshold(edges, 50, 255, cv2.THRESH_BINARY)
    edge_pct = round(float(np.count_nonzero(binary_edges)) / binary_edges.size * 100, 2)

    return edges, {
        "method": "prewitt",
        "kernel": "3×3 Prewitt",
        "edge_pixel_pct": edge_pct,
        "description": "Uniform-weight edge operator — simpler alternative to Sobel.",
        "preview_b64": _encode_preview(edges),
    }


# ══════════════════════════════════════════════════════════
# REGION-BASED SEGMENTATION (WATERSHED)
# ══════════════════════════════════════════════════════════

def watershed_segmentation(image: np.ndarray) -> Tuple[np.ndarray, Dict]:
    """
    Watershed Transformation.
    Region-based segmentation that treats the image as a topographic surface.
    Separates palm region, fingers, and background using marker-based watershed.
    
    Steps:
      1. Convert to grayscale and apply Otsu threshold
      2. Morphological opening to remove noise
      3. Sure background via dilation
      4. Distance transform for sure foreground
      5. Unknown region = background - foreground
      6. Marker labeling and watershed
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    
    # Otsu threshold
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Morphological opening (noise removal)
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)

    # Sure background (dilate)
    sure_bg = cv2.dilate(opening, kernel, iterations=3)

    # Distance transform for sure foreground
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist_transform, 0.5 * dist_transform.max(), 255, 0)
    sure_fg = sure_fg.astype(np.uint8)

    # Unknown region
    unknown = cv2.subtract(sure_bg, sure_fg)

    # Marker labeling
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0

    # Watershed requires BGR input
    if len(image.shape) == 2:
        color_img = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        color_img = image.copy()

    markers = cv2.watershed(color_img, markers)

    # Create overlay visualization
    overlay = color_img.copy()
    overlay[markers == -1] = [0, 0, 255]  # Red boundaries

    # Count regions
    num_regions = len(np.unique(markers)) - 1  # exclude background marker

    # Create colored region map
    region_map = np.zeros_like(color_img)
    unique_markers = np.unique(markers)
    colors = [(np.random.randint(50, 255), np.random.randint(50, 255), np.random.randint(50, 255))
              for _ in range(len(unique_markers))]
    for i, m in enumerate(unique_markers):
        if m <= 0:
            continue
        region_map[markers == m] = colors[i % len(colors)]

    return markers, {
        "method": "watershed",
        "num_regions": num_regions,
        "stages": [
            "Otsu thresholding",
            "Morphological opening",
            "Distance transform",
            "Marker-based watershed"
        ],
        "description": "Topographic segmentation separating palm, fingers, and background.",
        "threshold_b64": _encode_preview(thresh),
        "distance_transform_b64": _encode_preview(_normalize_to_uint8(dist_transform)),
        "overlay_b64": _encode_preview(overlay),
        "region_map_b64": _encode_preview(region_map),
        "preview_b64": _encode_preview(overlay),
    }


# ══════════════════════════════════════════════════════════
# MORPHOLOGICAL OPERATIONS
# ══════════════════════════════════════════════════════════

def morphological_operations(binary: np.ndarray, kernel_size: int = 5) -> Dict:
    """
    Apply all four fundamental morphological operations to a binary mask:
      - Erosion: shrinks foreground, removes small noise
      - Dilation: expands foreground, fills small holes
      - Opening (erosion → dilation): removes small foreground noise
      - Closing (dilation → erosion): fills small holes in foreground
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    eroded = cv2.erode(binary, kernel, iterations=1)
    dilated = cv2.dilate(binary, kernel, iterations=1)
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    return {
        "erosion": {
            "operation": "erosion",
            "kernel_size": kernel_size,
            "kernel_shape": "ellipse",
            "formula": "E = A ⊖ B",
            "description": "Shrinks foreground — removes small noise protrusions.",
            "foreground_pct": round(float(np.count_nonzero(eroded)) / eroded.size * 100, 2),
            "preview_b64": _encode_preview(eroded),
        },
        "dilation": {
            "operation": "dilation",
            "kernel_size": kernel_size,
            "kernel_shape": "ellipse",
            "formula": "D = A ⊕ B",
            "description": "Expands foreground — fills small gaps and holes.",
            "foreground_pct": round(float(np.count_nonzero(dilated)) / dilated.size * 100, 2),
            "preview_b64": _encode_preview(dilated),
        },
        "opening": {
            "operation": "opening",
            "kernel_size": kernel_size,
            "kernel_shape": "ellipse",
            "formula": "O = (A ⊖ B) ⊕ B",
            "description": "Erosion then dilation — cleans small foreground noise.",
            "foreground_pct": round(float(np.count_nonzero(opened)) / opened.size * 100, 2),
            "preview_b64": _encode_preview(opened),
        },
        "closing": {
            "operation": "closing",
            "kernel_size": kernel_size,
            "kernel_shape": "ellipse",
            "formula": "C = (A ⊕ B) ⊖ B",
            "description": "Dilation then erosion — fills small holes in foreground.",
            "foreground_pct": round(float(np.count_nonzero(closed)) / closed.size * 100, 2),
            "preview_b64": _encode_preview(closed),
        },
        "original": {
            "operation": "original",
            "foreground_pct": round(float(np.count_nonzero(binary)) / binary.size * 100, 2),
            "preview_b64": _encode_preview(binary),
            "description": "Original binary mask before morphological operations.",
        }
    }


# ══════════════════════════════════════════════════════════
# FULL SEGMENTATION PIPELINE
# ══════════════════════════════════════════════════════════

def run_full_segmentation(image: np.ndarray) -> Dict:
    """
    Run all segmentation methods and return comprehensive results
    including thresholding, edge detection, watershed, and morphology.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()
    results = {}

    # ── Thresholding ──────────────────────────────────────
    _, results["global_threshold"] = global_thresholding(gray)
    _, results["adaptive_threshold"] = adaptive_thresholding(gray)
    otsu_mask, results["otsu_threshold"] = otsu_thresholding(gray)

    # ── Edge Detection ────────────────────────────────────
    _, results["canny"] = canny_edges(gray)
    _, results["sobel"] = sobel_edges(gray)
    _, results["prewitt"] = prewitt_edges(gray)

    # ── Watershed ─────────────────────────────────────────
    bgr = image if len(image.shape) == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    _, results["watershed"] = watershed_segmentation(bgr)

    # ── Morphological Operations (on Otsu mask) ───────────
    results["morphology"] = morphological_operations(otsu_mask)

    # ── Palm Mask: cleaned via opening + closing ──────────
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    palm_mask = cv2.morphologyEx(otsu_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    palm_mask = cv2.morphologyEx(palm_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # Find largest contour as final palm region
    contours, _ = cv2.findContours(palm_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    final_mask = np.zeros_like(palm_mask)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(final_mask, [largest], -1, 255, cv2.FILLED)

    # Apply mask to original
    isolated = cv2.bitwise_and(bgr, bgr, mask=final_mask)

    results["palm_isolation"] = {
        "method": "otsu + morphology + contour",
        "description": "Final cleaned palm region mask isolating the hand from background.",
        "mask_b64": _encode_preview(final_mask),
        "isolated_palm_b64": _encode_preview(isolated),
    }

    results["original"] = {
        "preview_b64": _encode_preview(gray),
        "description": "Original grayscale input.",
    }

    return {
        "segmentation": results,
        "palm_mask": final_mask,
        "isolated_palm": isolated,
    }
