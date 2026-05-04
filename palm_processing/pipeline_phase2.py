"""
Phase 2 — Pipeline Orchestrator
=================================
Sequences all Phase 2 processing steps:
  1. Enhancement (Unit 2)
  2. Filtering / Noise Reduction
  3. Sharpening
  4. Segmentation (Thresholding, Edges, Watershed, Morphology)
  5. Palm Isolation

Returns intermediate outputs at each stage for frontend visualization.
"""

import cv2
import numpy as np
import base64
import time
from typing import Dict
from datetime import datetime

from .enhancement import run_all_enhancements, adaptive_enhance
from .filtering import run_all_filters, auto_select_filter, characterize_noise
from .sharpening import run_all_sharpening, adaptive_sharpen
from .segmentation import run_full_segmentation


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


def run_phase2_pipeline(b64_image: str, run_all: bool = True) -> Dict:
    """
    Execute the Phase 2 enhancement + segmentation pipeline.

    Args:
        b64_image: Base64-encoded input image
        run_all: If True, run all operations and return all intermediate results.
                 If False, run only the recommended/adaptive path (faster).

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

    # ── Stage 1: Enhancement ────────────────────────────────
    t = time.time()
    if run_all:
        enhancement_result = run_all_enhancements(gray)
        enhanced = enhancement_result["enhanced_image"]
        # Remove heavy image data from response, keep previews
        enhancement_data = {k: v for k, v in enhancement_result["enhancements"].items()}
    else:
        enhanced, adaptive_meta = adaptive_enhance(gray)
        enhancement_data = {"adaptive": adaptive_meta}

    log("enhancement", "success", (time.time() - t) * 1000,
        f"{'All operations' if run_all else 'Adaptive only'}")

    # ── Stage 2: Filtering ──────────────────────────────────
    t = time.time()
    if run_all:
        filtering_result = run_all_filters(enhanced)
        filtered = filtering_result["filtered_image"]
        filtering_data = {k: v for k, v in filtering_result["filters"].items()}
    else:
        filtered, auto_meta = auto_select_filter(enhanced)
        noise = characterize_noise(enhanced)
        filtering_data = {"auto_selected": auto_meta, "noise_analysis": noise}

    log("filtering", "success", (time.time() - t) * 1000,
        f"Recommended: {filtering_result['recommended'] if run_all else auto_meta.get('selected_filter', 'auto')}")

    # ── Stage 3: Sharpening ─────────────────────────────────
    t = time.time()
    if run_all:
        sharpening_result = run_all_sharpening(filtered)
        sharpened = sharpening_result["sharpened_image"]
        sharpening_data = {k: v for k, v in sharpening_result["sharpening"].items()}
    else:
        sharpened, sharp_meta = adaptive_sharpen(filtered)
        sharpening_data = {"adaptive": sharp_meta}

    log("sharpening", "success", (time.time() - t) * 1000,
        f"{'All methods' if run_all else 'Adaptive combined'}")

    # ── Stage 4: Segmentation ───────────────────────────────
    t = time.time()
    # Use the sharpened grayscale and original color image
    sharpened_bgr = cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR) if len(sharpened.shape) == 2 else sharpened
    seg_result = run_full_segmentation(sharpened_bgr)
    segmentation_data = {k: v for k, v in seg_result["segmentation"].items()
                         if k not in ("palm_mask", "isolated_palm")}
    palm_mask = seg_result["palm_mask"]
    isolated_palm = seg_result["isolated_palm"]

    log("segmentation", "success", (time.time() - t) * 1000,
        "Thresholding + Edges + Watershed + Morphology + Palm Isolation")

    # ── Final output ────────────────────────────────────────
    total_ms = (time.time() - pipeline_start) * 1000
    log("pipeline_complete", "success", total_ms, "Phase 2 complete")

    return {
        "success": True,
        "stages": {
            "enhancement": enhancement_data,
            "filtering": filtering_data,
            "sharpening": sharpening_data,
            "segmentation": segmentation_data,
        },
        "outputs": {
            "original_b64": _encode_preview(gray),
            "enhanced_b64": _encode_preview(enhanced),
            "filtered_b64": _encode_preview(filtered),
            "sharpened_b64": _encode_preview(sharpened),
            "palm_mask_b64": _encode_preview(palm_mask),
            "isolated_palm_b64": _encode_preview(isolated_palm),
        },
        "preprocessing_logs": logs,
        "total_duration_ms": round(total_ms, 2),
        "summary": {
            "enhancement_method": "adaptive" if not run_all else "all",
            "filter_recommended": filtering_data.get("auto_selected", {}).get("selected_filter", "N/A")
                                  if not run_all else filtering_result.get("recommended", "N/A"),
            "sharpening_method": "adaptive_combined",
            "segmentation_methods": ["global_threshold", "adaptive_threshold", "otsu",
                                      "canny", "sobel", "prewitt", "watershed", "morphology"],
            "engine": "OpenCV Phase 2 Pipeline v1.0",
        }
    }
