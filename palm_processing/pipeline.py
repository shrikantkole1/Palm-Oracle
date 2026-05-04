"""
Phase 1 — Preprocessing Pipeline Orchestrator
==============================================
Orchestrates the full Phase 1 pipeline:
  1. Image Quality Validation (blur, exposure, contrast, framing)
  2. Color Space Analysis (RGB, HSV, YUV, YCbCr + best selection)
  3. Sampling & Quantization (resize, CLAHE, quantize)

Returns unified results with quality metrics, selected color model,
normalized image, and complete preprocessing logs.
"""

import cv2
import numpy as np
import base64
import time
from typing import Dict, Optional
from datetime import datetime

from .quality_validation import validate_image_quality
from .color_space import evaluate_color_spaces, get_channel_previews
from .sampling_quantization import standardize_image


def decode_base64_image(b64_string: str) -> np.ndarray:
    """Decode a base64 image string into an OpenCV BGR numpy array."""
    # Strip data URI prefix if present
    if "," in b64_string:
        b64_string = b64_string.split(",", 1)[1]
    
    img_bytes = base64.b64decode(b64_string)
    nparr = np.frombuffer(img_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if image is None:
        raise ValueError("Failed to decode image. Ensure the image is a valid JPEG or PNG.")
    
    return image


def encode_image_b64(image: np.ndarray, quality: int = 85) -> str:
    """Encode an OpenCV BGR image to base64 JPEG string."""
    _, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf).decode("utf-8")


def run_phase1_pipeline(b64_image: str, skip_quality_check: bool = False) -> Dict:
    """
    Execute the complete Phase 1 preprocessing pipeline.

    Args:
        b64_image: Base64-encoded input image (with or without data URI prefix)
        skip_quality_check: If True, skip quality validation and proceed regardless

    Returns:
        Complete pipeline result dictionary with:
          - quality_validation: blur/exposure/contrast/framing metrics
          - color_space_analysis: evaluation of all 4 color spaces + best pick
          - standardization: resize/normalize/quantize metadata
          - preprocessed_image_b64: the final standardized image
          - preprocessing_logs: timestamped log of every step
    """
    pipeline_start = time.time()
    logs = []
    
    def log(step: str, status: str, duration_ms: float, details: str = ""):
        logs.append({
            "timestamp": datetime.now().isoformat(),
            "step": step,
            "status": status,
            "duration_ms": round(duration_ms, 2),
            "details": details
        })

    # ── Step 0: Decode Image ────────────────────────────────
    t0 = time.time()
    try:
        image = decode_base64_image(b64_image)
        log("image_decode", "success", (time.time() - t0) * 1000,
            f"Decoded image: {image.shape[1]}x{image.shape[0]}, {image.shape[2]} channels")
    except Exception as e:
        log("image_decode", "error", (time.time() - t0) * 1000, str(e))
        return {
            "success": False,
            "error": f"Image decode failed: {str(e)}",
            "preprocessing_logs": logs
        }

    # ── Step 1: Quality Validation ──────────────────────────
    t1 = time.time()
    quality_result = validate_image_quality(image)
    log("quality_validation", "success", (time.time() - t1) * 1000,
        f"Overall: {quality_result['overall_label']} ({quality_result['overall_score']}/100)")

    # Remove histogram bins from response (too large for JSON)
    if "histogram_bins" in quality_result.get("checks", {}).get("exposure", {}):
        del quality_result["checks"]["exposure"]["histogram_bins"]

    if not skip_quality_check and not quality_result["passed"]:
        return {
            "success": False,
            "stage": "quality_validation",
            "quality_validation": quality_result,
            "error": "Image quality check failed. " + quality_result["recommendation"],
            "feedback": quality_result["feedback"],
            "preprocessing_logs": logs,
            "total_duration_ms": round((time.time() - pipeline_start) * 1000, 2)
        }

    # ── Step 2: Color Space Analysis ────────────────────────
    t2 = time.time()
    color_result = evaluate_color_spaces(image)
    log("color_space_analysis", "success", (time.time() - t2) * 1000,
        f"Best color space: {color_result['best_color_space']} (score: {color_result['best_score']})")

    # ── Step 3: Image Standardization ───────────────────────
    t3 = time.time()
    standardized_image, standardization_result = standardize_image(image)
    log("standardization", "success", (time.time() - t3) * 1000,
        f"Output: {standardized_image.shape[1]}x{standardized_image.shape[0]}")

    # ── Encode final output ─────────────────────────────────
    preprocessed_b64 = encode_image_b64(standardized_image)

    total_duration = (time.time() - pipeline_start) * 1000
    log("pipeline_complete", "success", total_duration, "All Phase 1 steps completed.")

    return {
        "success": True,
        "quality_validation": quality_result,
        "color_space_analysis": {
            "best_color_space": color_result["best_color_space"],
            "best_score": color_result["best_score"],
            "recommendation": color_result["recommendation"],
            "evaluations": color_result["evaluations"],
        },
        "standardization": {
            "pipeline": standardization_result["pipeline"],
            "output_resolution": standardization_result["output_resolution"],
        },
        "images": {
            "original_b64": standardization_result.get("original_b64", ""),
            "preprocessed_b64": preprocessed_b64,
        },
        "preprocessing_logs": logs,
        "total_duration_ms": round(total_duration, 2),
        "summary": {
            "quality_score": quality_result["overall_score"],
            "quality_label": quality_result["overall_label"],
            "selected_color_model": color_result["best_color_space"],
            "output_size": "512x512",
            "engine": "OpenCV Phase 1 Pipeline v1.0"
        }
    }
