"""
Phase 4 — Pipeline Orchestrator
=================================
Sequences all Phase 4 processing steps:
  1. Feature vector extraction (from Phase 3)
  2. CNN-style embedding extraction
  3. Multi-model classification (SVM, RF, KNN, GB)
  4. Ensemble meta-classification
  5. Explainability overlays
  6. Trait score generation

Returns all intermediate outputs for frontend visualization.
"""

import cv2
import numpy as np
import base64
import time
from typing import Dict
from datetime import datetime

from .feature_extraction import run_full_feature_extraction, build_feature_vector
from .classifier import run_classification
from .explainability import run_explainability


def _encode_preview(image: np.ndarray, quality: int = 80) -> str:
    _, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf).decode("utf-8")


def decode_base64_image(b64_string: str) -> np.ndarray:
    if "," in b64_string:
        b64_string = b64_string.split(",", 1)[1]
    img_bytes = base64.b64decode(b64_string)
    nparr = np.frombuffer(img_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Failed to decode image.")
    return image


def run_phase4_pipeline(b64_image: str) -> Dict:
    """
    Execute the Phase 4 recognition and explainability pipeline.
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
        feat_result = run_full_feature_extraction(gray, image)
        fv_data = build_feature_vector(gray, image)
        feature_vector = fv_data["feature_vector"]
        log("feature_extraction", "success", (time.time() - t) * 1000,
            f"{len(feature_vector)} features")
    except Exception as e:
        return {"success": False, "error": f"Feature extraction failed: {str(e)}", "logs": logs}

    # ── Stage 2: Classification ─────────────────────────────
    t = time.time()
    try:
        classification = run_classification(feature_vector, gray)
        log("classification", "success", (time.time() - t) * 1000,
            f"Ensemble: {classification['ensemble']['prediction']} ({classification['ensemble']['confidence']:.0%})")
    except Exception as e:
        classification = {"error": str(e)}
        log("classification", "error", (time.time() - t) * 1000, str(e))

    # ── Stage 3: Explainability ─────────────────────────────
    t = time.time()
    try:
        explain = run_explainability(gray, image, classification)
        log("explainability", "success", (time.time() - t) * 1000,
            "All overlays generated")
    except Exception as e:
        explain = {"error": str(e)}
        log("explainability", "error", (time.time() - t) * 1000, str(e))

    # ── Final output ────────────────────────────────────────
    total_ms = (time.time() - pipeline_start) * 1000
    log("pipeline_complete", "success", total_ms, "Phase 4 complete")

    return {
        "success": True,
        "stages": {
            "feature_extraction": {
                "feature_vector": fv_data,
                "summary": feat_result.get("summary", {}),
            },
            "classification": classification,
            "explainability": explain.get("explainability", explain),
        },
        "outputs": {
            "original_b64": _encode_preview(image),
        },
        "preprocessing_logs": logs,
        "total_duration_ms": round(total_ms, 2),
        "summary": {
            "feature_count": len(feature_vector),
            "ensemble_prediction": classification.get("ensemble", {}).get("prediction", "N/A"),
            "ensemble_confidence": classification.get("ensemble", {}).get("confidence", 0),
            "trait_scores": classification.get("trait_scores", {}),
            "models_used": ["SVM", "Random Forest", "KNN", "Gradient Boosting"],
            "engine": "OpenCV Phase 4 Pipeline v1.0",
        }
    }
