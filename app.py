"""
Palm Oracle — FastAPI Backend
==============================
Phase 1, 2 & 3 API endpoints for image processing pipeline.
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import cv2
import numpy as np
import base64

# Phase 1
from palm_processing.pipeline import run_phase1_pipeline, decode_base64_image, encode_image_b64
from palm_processing.quality_validation import validate_image_quality
from palm_processing.color_space import evaluate_color_spaces, get_channel_previews
from palm_processing.sampling_quantization import standardize_image
from palm_processing.preprocessing import preprocess_image
from palm_processing.feature_extraction import (
    run_full_feature_extraction, extract_contours, convex_hull_analysis,
    chain_code_representation, fourier_descriptors, extract_region_properties,
    extract_glcm_features
)

# Phase 2
from palm_processing.enhancement import run_all_enhancements
from palm_processing.filtering import run_all_filters
from palm_processing.sharpening import run_all_sharpening
from palm_processing.segmentation import run_full_segmentation
from palm_processing.pipeline_phase2 import run_phase2_pipeline

# Phase 3
from palm_processing.transforms import run_all_transforms, dft_analysis, dct_analysis, affine_correction, svd_analysis
from palm_processing.compression import run_all_compression, jpeg_benchmark, huffman_encode, run_length_encode, scalar_quantization, vector_quantization
from palm_processing.pipeline_phase3 import run_phase3_pipeline

# Phase 4
from palm_processing.classifier import run_classification
from palm_processing.explainability import run_explainability
from palm_processing.pipeline_phase4 import run_phase4_pipeline

app = FastAPI(
    title="Palm Oracle API",
    description="Phase 1–4: Full Image Processing, Recognition & Explainability Pipeline",
    version="4.0.0"
)

# CORS — allow frontend dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request Models ──────────────────────────────────────────

class Base64ImageRequest(BaseModel):
    image: str                          # Base64-encoded image (with or without data URI prefix)
    skip_quality_check: Optional[bool] = False


# ── Health Check ────────────────────────────────────────────

@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "engine": "Palm Oracle Pipeline",
        "version": "4.0.0",
        "phases": [
            "Phase 1: Preprocessing", 
            "Phase 2: Enhancement & Segmentation", 
            "Phase 3: Features, Transforms & Compression",
            "Phase 4: Recognition & Explainability"
        ],
        "modules": [
            "quality_validation", "color_space_analysis", "sampling_quantization",
            "enhancement", "filtering", "sharpening", "segmentation",
            "feature_extraction", "transforms", "compression",
            "classifier", "explainability"
        ]
    }


# ── Phase 1 Endpoints ──────────────────────────────────────

@app.post("/api/validate")
async def validate_quality(req: Base64ImageRequest):
    """Image Quality Validation endpoint."""
    try:
        image = decode_base64_image(req.image)
        result = validate_image_quality(image)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Validation error: {str(e)}")


@app.post("/api/color-analysis")
async def analyze_color_spaces(req: Base64ImageRequest):
    """Color Space Analysis endpoint."""
    try:
        image = decode_base64_image(req.image)
        evaluation = evaluate_color_spaces(image)
        channels = get_channel_previews(image)
        return {**evaluation, "channel_previews": channels}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Color analysis error: {str(e)}")


@app.post("/api/standardize")
async def standardize(req: Base64ImageRequest):
    """Image Standardization endpoint."""
    try:
        image = decode_base64_image(req.image)
        standardized, metadata = standardize_image(image)
        return {"success": True, **metadata}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Standardization error: {str(e)}")


@app.post("/api/preprocess")
async def full_preprocess(req: Base64ImageRequest):
    """Full Phase 1 Pipeline endpoint."""
    try:
        result = run_phase1_pipeline(req.image, skip_quality_check=req.skip_quality_check)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline error: {str(e)}")


@app.post("/api/analyze")
async def analyze_palm(file: UploadFile = File(...)):
    """Legacy endpoint: Upload file → preprocess → basic feature extraction."""
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image file")

    # Run Phase 1 pipeline
    b64 = base64.b64encode(cv2.imencode(".jpg", img)[1]).decode("utf-8")
    pipeline_result = run_phase1_pipeline(b64, skip_quality_check=True)

    # Basic feature extraction
    preprocessed = preprocess_image(img)

    return {
        "status": "success",
        "pipeline": pipeline_result,
        "predictions": {"personality": "Strong and stable"}
    }


# ── Phase 2 Endpoints ───────────────────────────────────────

@app.post("/api/enhance")
async def enhance(req: Base64ImageRequest):
    """Phase 2: Enhancement endpoint."""
    try:
        image = decode_base64_image(req.image)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        result = run_all_enhancements(gray)
        del result["enhanced_image"]
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Enhancement error: {str(e)}")


@app.post("/api/filter")
async def filter_image(req: Base64ImageRequest):
    """Phase 2: Filtering endpoint."""
    try:
        image = decode_base64_image(req.image)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        result = run_all_filters(gray)
        del result["filtered_image"]
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Filter error: {str(e)}")


@app.post("/api/sharpen")
async def sharpen(req: Base64ImageRequest):
    """Phase 2: Sharpening endpoint."""
    try:
        image = decode_base64_image(req.image)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        result = run_all_sharpening(gray)
        del result["sharpened_image"]
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Sharpening error: {str(e)}")


@app.post("/api/segment")
async def segment(req: Base64ImageRequest):
    """Phase 2: Segmentation endpoint."""
    try:
        image = decode_base64_image(req.image)
        result = run_full_segmentation(image)
        del result["palm_mask"]
        del result["isolated_palm"]
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Segmentation error: {str(e)}")


@app.post("/api/phase2")
async def full_phase2(req: Base64ImageRequest):
    """Full Phase 2 Pipeline endpoint."""
    try:
        result = run_phase2_pipeline(req.image, run_all=True)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Phase 2 pipeline error: {str(e)}")


# ── Phase 3 Endpoints ───────────────────────────────────────

@app.post("/api/features")
async def extract_features(req: Base64ImageRequest):
    """
    Phase 3: Feature Extraction endpoint.
    Runs boundary, region, and texture feature extraction.
    Returns contours, convex hull, chain code, Fourier descriptors,
    region properties, GLCM, and combined feature vector.
    """
    try:
        image = decode_base64_image(req.image)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        result = run_full_feature_extraction(gray, image)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Feature extraction error: {str(e)}")


@app.post("/api/transforms")
async def apply_transforms(req: Base64ImageRequest):
    """
    Phase 3: Transform Domain Processing endpoint.
    Runs DFT, DCT, Affine transformations, and SVD.
    """
    try:
        image = decode_base64_image(req.image)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        result = run_all_transforms(gray, image)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Transform error: {str(e)}")


@app.post("/api/compression")
async def compress(req: Base64ImageRequest):
    """
    Phase 3: Compression endpoint.
    Runs JPEG benchmarking, RLE, Huffman coding, and quantization.
    """
    try:
        image = decode_base64_image(req.image)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, binary_mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        result = run_all_compression(gray, binary_mask)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Compression error: {str(e)}")


@app.post("/api/phase3")
async def full_phase3(req: Base64ImageRequest):
    """
    Full Phase 3 Pipeline endpoint.
    Runs feature extraction → transforms → compression.
    Returns intermediate outputs at each stage for visualization.
    """
    try:
        result = run_phase3_pipeline(req.image, run_all=True)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Phase 3 pipeline error: {str(e)}")


# ── Phase 4 Endpoints ───────────────────────────────────────

@app.post("/api/classify")
async def classify(req: Base64ImageRequest):
    """Phase 4: Classification endpoint."""
    try:
        image = decode_base64_image(req.image)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # Using built-in extraction utilities from existing imports
        from palm_processing.feature_extraction import run_full_feature_extraction
        features = run_full_feature_extraction(gray, image)
        result = run_classification(features["feature_vector"])
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Classification error: {str(e)}")


@app.post("/api/explain")
async def explain(req: Base64ImageRequest):
    """Phase 4: Explainability endpoint."""
    try:
        image = decode_base64_image(req.image)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        result = run_explainability(gray, image)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Explainability error: {str(e)}")


@app.post("/api/phase4")
async def full_phase4(req: Base64ImageRequest):
    """Full Phase 4 Pipeline endpoint."""
    try:
        result = run_phase4_pipeline(req.image)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Phase 4 pipeline error: {str(e)}")


# ── Run ─────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    print("=" * 50)
    print("  Palm Oracle — API Server (Phase 1 + 2 + 3)")
    print("  URL: http://localhost:8000")
    print("  Docs: http://localhost:8000/docs")
    print("=" * 50)
    uvicorn.run(app, host="0.0.0.0", port=8000)
