"""
Phase 4 — Explainability Engine
=================================
Generates visual debugging overlays for interpretable AI:
  - Palm line overlay (detected edges on original)
  - Segmented region overlay (colored regions)
  - Contour boundary visualization
  - Feature heatmap (gradient-based importance)
  - Prediction confidence gauge
  - Combined explainability composite
"""

import cv2
import numpy as np
import base64
from typing import Dict, Optional


def _encode_preview(image: np.ndarray, quality: int = 85) -> str:
    _, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf).decode("utf-8")


def _normalize_to_uint8(img: np.ndarray) -> np.ndarray:
    mn, mx = img.min(), img.max()
    if mx - mn == 0:
        return np.zeros_like(img, dtype=np.uint8)
    return ((img - mn) / (mx - mn) * 255).astype(np.uint8)


def palm_line_overlay(gray: np.ndarray, image_bgr: np.ndarray) -> Dict:
    """Overlay detected palm lines (Canny edges) on the original image."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
    edges = cv2.Canny(blurred, 30, 100)
    # Dilate to make lines visible
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)

    overlay = image_bgr.copy()
    overlay[edges > 0] = [0, 255, 255]  # Cyan lines

    # Count and measure lines
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    long_lines = [c for c in contours if cv2.arcLength(c, False) > 30]

    return {
        "method": "palm_line_overlay",
        "total_edge_contours": len(contours),
        "significant_lines": len(long_lines),
        "edge_pixel_pct": round(float(np.count_nonzero(edges)) / edges.size * 100, 2),
        "preview_b64": _encode_preview(overlay),
    }


def region_overlay(gray: np.ndarray, image_bgr: np.ndarray) -> Dict:
    """Color-coded segmented region overlay."""
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    overlay = image_bgr.copy()
    mask = np.zeros_like(overlay)

    colors = [(46, 204, 113), (52, 152, 219), (155, 89, 182), (241, 196, 15), (231, 76, 60)]
    for i, cnt in enumerate(sorted(contours, key=cv2.contourArea, reverse=True)[:5]):
        cv2.drawContours(mask, [cnt], -1, colors[i % len(colors)], cv2.FILLED)

    overlay = cv2.addWeighted(overlay, 0.6, mask, 0.4, 0)

    return {
        "method": "region_overlay",
        "num_regions": min(len(contours), 5),
        "preview_b64": _encode_preview(overlay),
    }


def contour_boundary_overlay(gray: np.ndarray, image_bgr: np.ndarray) -> Dict:
    """Contour boundaries with convex hull and defects visualization."""
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    overlay = image_bgr.copy()
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(overlay, [largest], -1, (0, 255, 0), 2)
        hull = cv2.convexHull(largest)
        cv2.drawContours(overlay, [hull], -1, (0, 255, 255), 2)

        # Centroid
        M = cv2.moments(largest)
        if M["m00"] > 0:
            cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
            cv2.circle(overlay, (cx, cy), 8, (0, 0, 255), -1)

    return {
        "method": "contour_boundary",
        "num_contours": len(contours),
        "preview_b64": _encode_preview(overlay),
    }


def feature_heatmap(gray: np.ndarray, image_bgr: np.ndarray) -> Dict:
    """Gradient-based feature importance heatmap."""
    # Compute gradient magnitude as proxy for feature importance
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(sobel_x**2 + sobel_y**2)

    # Smooth and normalize
    heatmap = cv2.GaussianBlur(magnitude, (21, 21), 0)
    heatmap_norm = _normalize_to_uint8(heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)

    # Blend with original
    overlay = cv2.addWeighted(image_bgr, 0.5, heatmap_color, 0.5, 0)

    # Compute importance distribution
    total = float(np.sum(heatmap))
    h, w = gray.shape
    quadrants = {
        "top_left": round(float(np.sum(heatmap[:h//2, :w//2])) / total * 100, 1),
        "top_right": round(float(np.sum(heatmap[:h//2, w//2:])) / total * 100, 1),
        "bottom_left": round(float(np.sum(heatmap[h//2:, :w//2])) / total * 100, 1),
        "bottom_right": round(float(np.sum(heatmap[h//2:, w//2:])) / total * 100, 1),
    }

    return {
        "method": "feature_heatmap",
        "quadrant_importance": quadrants,
        "heatmap_b64": _encode_preview(heatmap_color),
        "preview_b64": _encode_preview(overlay),
    }


def confidence_visualization(predictions: Dict, image_bgr: np.ndarray) -> Dict:
    """Create a visual confidence gauge overlay on the image."""
    h, w = image_bgr.shape[:2]
    overlay = image_bgr.copy()
    dark = np.zeros_like(overlay)
    overlay = cv2.addWeighted(overlay, 0.3, dark, 0.7, 0)

    y_offset = 30
    ensemble = predictions.get("ensemble", {})
    models = predictions.get("models", {})
    traits = predictions.get("trait_scores", {})

    # Draw ensemble prediction
    label = f"Prediction: {ensemble.get('prediction', 'N/A')}"
    conf = ensemble.get('confidence', 0)
    cv2.putText(overlay, label, (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (212, 175, 55), 2)
    y_offset += 30
    cv2.putText(overlay, f"Confidence: {conf:.1%}", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    y_offset += 40

    # Per-model bars
    for name, data in models.items():
        c = data.get("confidence", 0)
        bar_w = int(c * (w - 160))
        color = (46, 204, 113) if c > 0.7 else (241, 196, 15) if c > 0.4 else (231, 76, 60)
        cv2.putText(overlay, name[:12], (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
        cv2.rectangle(overlay, (140, y_offset - 12), (140 + bar_w, y_offset), color, cv2.FILLED)
        cv2.putText(overlay, f"{c:.0%}", (145 + bar_w, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        y_offset += 25

    # Trait scores
    y_offset += 15
    cv2.putText(overlay, "TRAIT SCORES", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (212, 175, 55), 1)
    y_offset += 25
    for trait, score in traits.items():
        bar_w = int(score / 100 * (w - 160))
        cv2.putText(overlay, trait[:10], (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 180, 180), 1)
        cv2.rectangle(overlay, (140, y_offset - 10), (140 + bar_w, y_offset), (155, 89, 182), cv2.FILLED)
        cv2.putText(overlay, str(score), (145 + bar_w, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        y_offset += 22

    return {
        "method": "confidence_visualization",
        "preview_b64": _encode_preview(overlay),
    }


def run_explainability(gray: np.ndarray, image_bgr: np.ndarray,
                        predictions: Optional[Dict] = None) -> Dict:
    """Run all explainability overlays and return results."""
    results = {}

    results["palm_lines"] = palm_line_overlay(gray, image_bgr)
    results["regions"] = region_overlay(gray, image_bgr)
    results["contours"] = contour_boundary_overlay(gray, image_bgr)
    results["heatmap"] = feature_heatmap(gray, image_bgr)

    if predictions:
        results["confidence"] = confidence_visualization(predictions, image_bgr)

    return {
        "explainability": results,
        "description": "Visual debugging overlays for interpretable palm analysis.",
    }
