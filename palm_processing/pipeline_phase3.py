"""
Phase 3 — Pipeline Orchestrator
=================================
Sequences all Phase 3 processing steps:
  1. Feature Extraction (Boundary, Region, Texture)
  2. Transform Domain Processing (DFT, DCT, Affine, SVD)
  3. Compression (JPEG, RLE, Huffman, Quantization)

Returns intermediate outputs at each stage for frontend visualization.
"""

import cv2
import numpy as np
import base64
import time
from typing import Dict, Optional
from datetime import datetime

from .feature_extraction import run_full_feature_extraction
from .transforms import run_all_transforms
from .compression import run_all_compression


def _encode_preview(image: np.ndarray, quality: int = 80) -> str:
    _, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf).decode("utf-8")


def decode_base64_image(b64_string: str) -> np.ndarray:
    """Decode base64 image string to OpenCV BGR numpy array."""
    if "," in b64_string:
        b64_string = b64_string.split(",", 1)[1]
    img_bytes = base64.b64decode(b64_string)
    nparr = np.frombuffer(img_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Failed to decode image.")
    return image


def run_phase3_pipeline(b64_image: str, run_all: bool = True) -> Dict:
    """
    Execute the Phase 3 feature extraction, transform, and compression pipeline.

    Args:
        b64_image: Base64-encoded input image
        run_all: If True, run all operations and return all intermediate results.

    Returns:
        Dictionary with intermediate outputs at each stage.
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

    # ── Decode ──────────────────────────────────────────────
    t = time.time()
    try:
        image = decode_base64_image(b64_image)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        log("decode", "success", (time.time() - t) * 1000,
            f"{image.shape[1]}x{image.shape[0]}")
    except Exception as e:
        return {"success": False, "error": str(e), "logs": logs}

    # ── Stage 1: Feature Extraction ─────────────────────────
    t = time.time()
    try:
        feature_result = run_full_feature_extraction(gray, image)
        log("feature_extraction", "success", (time.time() - t) * 1000,
            f"{feature_result['summary']['total_features']} features extracted")
    except Exception as e:
        feature_result = {"error": str(e)}
        log("feature_extraction", "error", (time.time() - t) * 1000, str(e))

    # ── Stage 2: Transform Domain Processing ────────────────
    t = time.time()
    try:
        transform_result = run_all_transforms(gray, image)
        log("transforms", "success", (time.time() - t) * 1000,
            "DFT + DCT + Affine + SVD")
    except Exception as e:
        transform_result = {"error": str(e)}
        log("transforms", "error", (time.time() - t) * 1000, str(e))

    # ── Stage 3: Compression ────────────────────────────────
    t = time.time()
    try:
        # Generate binary mask for RLE
        _, binary_mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        compression_result = run_all_compression(gray, binary_mask)
        log("compression", "success", (time.time() - t) * 1000,
            "JPEG + RLE + Huffman + Quantization")
    except Exception as e:
        compression_result = {"error": str(e)}
        log("compression", "error", (time.time() - t) * 1000, str(e))

    # ── Final output ────────────────────────────────────────
    total_ms = (time.time() - pipeline_start) * 1000
    log("pipeline_complete", "success", total_ms, "Phase 3 complete")

    return {
        "success": True,
        "stages": {
            "feature_extraction": feature_result.get("features", feature_result),
            "transforms": transform_result.get("transforms", transform_result),
            "compression": compression_result.get("compression", compression_result),
        },
        "summaries": {
            "features": feature_result.get("summary", {}),
            "transforms": transform_result.get("summary", {}),
            "compression": compression_result.get("summary", {}),
        },
        "outputs": {
            "original_b64": _encode_preview(gray),
        },
        "preprocessing_logs": logs,
        "total_duration_ms": round(total_ms, 2),
        "summary": {
            "feature_count": feature_result.get("summary", {}).get("total_features", 0),
            "transform_methods": ["DFT", "DCT", "Affine", "SVD"],
            "compression_methods": ["JPEG", "RLE", "Huffman", "Scalar QZ", "Vector QZ"],
            "engine": "OpenCV Phase 3 Pipeline v1.0",
        }
    }
