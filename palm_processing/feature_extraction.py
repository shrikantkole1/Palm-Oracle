"""
Phase 3 — Feature Extraction Engine
=====================================
Implements comprehensive feature extraction from Units 3 & 5:

  Boundary-Based Features:
    - Contour detection & perimeter estimation
    - Convex hull analysis (convexity defects)
    - Chain-code representation (Freeman 8-connectivity)
    - Fourier descriptors for shape modeling

  Region-Based Features:
    - Area, Euler number, eccentricity, solidity
    - Orientation, centroid, bounding box
    - Shape descriptors (aspect ratio, extent, compactness)

  Texture Features (GLCM):
    - Contrast, correlation, energy, homogeneity
    - Multi-angle analysis (0°, 45°, 90°, 135°)
"""

import cv2
import numpy as np
import base64
from typing import Dict, Tuple, List, Optional
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import label, regionprops


def _encode_preview(image: np.ndarray, quality: int = 80) -> str:
    """Encode grayscale or BGR image to base64 JPEG."""
    _, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf).decode("utf-8")


def _normalize_to_uint8(img: np.ndarray) -> np.ndarray:
    mn, mx = img.min(), img.max()
    if mx - mn == 0:
        return np.zeros_like(img, dtype=np.uint8)
    return ((img - mn) / (mx - mn) * 255).astype(np.uint8)


# ══════════════════════════════════════════════════════════
# BOUNDARY-BASED FEATURE EXTRACTION
# ══════════════════════════════════════════════════════════

def extract_contours(gray: np.ndarray, image_bgr: Optional[np.ndarray] = None) -> Dict:
    """
    Contour Detection & Perimeter Estimation.
    Finds all contours using Suzuki-Abe algorithm, computes perimeters,
    areas, and draws contour visualization overlay.
    """
    # Threshold for contour detection
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    # Sort contours by area (largest first)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    # Draw contour visualization
    if image_bgr is not None:
        vis = image_bgr.copy()
    else:
        vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    contour_data = []
    colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255)]
    for i, cnt in enumerate(contours[:10]):  # Top 10 contours
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
        color = colors[i % len(colors)]
        cv2.drawContours(vis, [cnt], -1, color, 2)
        contour_data.append({
            "index": i,
            "area": round(float(area), 2),
            "perimeter": round(float(perimeter), 2),
            "circularity": round(4 * np.pi * area / (perimeter ** 2 + 1e-10), 4),
        })

    return {
        "method": "contour_detection",
        "total_contours": len(contours),
        "top_contours": contour_data,
        "description": "Suzuki-Abe contour tracing with perimeter and circularity metrics.",
        "preview_b64": _encode_preview(vis),
    }


def convex_hull_analysis(gray: np.ndarray, image_bgr: Optional[np.ndarray] = None) -> Dict:
    """
    Convex Hull Analysis.
    Computes the convex hull of the largest contour and identifies
    convexity defects (finger gaps in palm images).
    """
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return {"method": "convex_hull", "error": "No contours found"}

    largest = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(largest)
    hull_area = cv2.contourArea(hull)
    contour_area = cv2.contourArea(largest)
    solidity = contour_area / (hull_area + 1e-10)

    # Convexity defects
    hull_idx = cv2.convexHull(largest, returnPoints=False)
    defects = None
    defect_data = []
    if hull_idx is not None and len(hull_idx) > 3 and len(largest) > 3:
        try:
            defects = cv2.convexityDefects(largest, hull_idx)
        except cv2.error:
            defects = None

    if defects is not None:
        for i in range(defects.shape[0]):
            s, e, f, d = defects[i, 0]
            depth = d / 256.0
            if depth > 10:  # Filter shallow defects
                defect_data.append({
                    "depth": round(float(depth), 2),
                    "start_idx": int(s),
                    "end_idx": int(e),
                    "far_idx": int(f),
                })

    # Visualization
    if image_bgr is not None:
        vis = image_bgr.copy()
    else:
        vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(vis, [largest], -1, (0, 255, 0), 2)
    cv2.drawContours(vis, [hull], -1, (0, 255, 255), 2)

    if defects is not None:
        for i in range(defects.shape[0]):
            s, e, f, d = defects[i, 0]
            if d / 256.0 > 10:
                far = tuple(largest[f][0])
                cv2.circle(vis, far, 6, (0, 0, 255), -1)

    return {
        "method": "convex_hull",
        "contour_area": round(float(contour_area), 2),
        "hull_area": round(float(hull_area), 2),
        "solidity": round(float(solidity), 4),
        "hull_vertices": len(hull),
        "convexity_defects": defect_data,
        "num_significant_defects": len(defect_data),
        "description": "Convex hull with convexity defects identifying finger gaps.",
        "preview_b64": _encode_preview(vis),
    }


def chain_code_representation(gray: np.ndarray) -> Dict:
    """
    Freeman Chain Code Representation (8-connectivity).
    Encodes the boundary of the largest contour as a sequence of
    directional codes (0-7), providing a compact shape descriptor.
    """
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    if not contours:
        return {"method": "chain_code", "error": "No contours found"}

    largest = max(contours, key=cv2.contourArea)
    points = largest.squeeze()
    if len(points.shape) < 2:
        return {"method": "chain_code", "error": "Contour too small"}

    # Freeman direction mapping: dx, dy -> code
    # 0=right, 1=upper-right, 2=up, 3=upper-left, 4=left, 5=lower-left, 6=down, 7=lower-right
    direction_map = {
        (1, 0): 0, (1, -1): 1, (0, -1): 2, (-1, -1): 3,
        (-1, 0): 4, (-1, 1): 5, (0, 1): 6, (1, 1): 7
    }

    chain = []
    for i in range(len(points) - 1):
        dx = int(np.clip(points[i + 1][0] - points[i][0], -1, 1))
        dy = int(np.clip(points[i + 1][1] - points[i][1], -1, 1))
        code = direction_map.get((dx, dy), -1)
        if code >= 0:
            chain.append(code)

    # Chain code histogram (direction distribution)
    hist = [0] * 8
    for c in chain:
        hist[c] += 1
    total = len(chain) if chain else 1
    hist_pct = [round(h / total * 100, 2) for h in hist]

    # First difference chain code (rotation invariant)
    first_diff = []
    for i in range(len(chain) - 1):
        diff = (chain[i + 1] - chain[i]) % 8
        first_diff.append(diff)

    return {
        "method": "chain_code",
        "chain_length": len(chain),
        "chain_sample": chain[:50],  # First 50 codes for preview
        "direction_histogram": hist,
        "direction_distribution_pct": hist_pct,
        "first_difference_sample": first_diff[:50],
        "dominant_direction": int(np.argmax(hist)),
        "description": "Freeman 8-connected chain code encoding the palm boundary direction sequence.",
    }


def fourier_descriptors(gray: np.ndarray, num_descriptors: int = 32) -> Dict:
    """
    Fourier Descriptors for Shape Modeling.
    Applies DFT to the contour coordinates to obtain frequency-domain
    shape descriptors. Low-frequency components capture overall shape;
    high-frequency components capture fine detail.
    """
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    if not contours:
        return {"method": "fourier_descriptors", "error": "No contours found"}

    largest = max(contours, key=cv2.contourArea)
    points = largest.squeeze().astype(np.float64)
    if len(points.shape) < 2:
        return {"method": "fourier_descriptors", "error": "Contour too small"}

    # Convert to complex representation: z(t) = x(t) + j·y(t)
    complex_contour = points[:, 0] + 1j * points[:, 1]

    # Apply DFT
    fft_result = np.fft.fft(complex_contour)

    # Normalize: divide by DC component for translation invariance
    dc = np.abs(fft_result[0]) + 1e-10
    normalized_fft = np.abs(fft_result) / dc

    # Take first N descriptors (low-frequency = overall shape)
    n = min(num_descriptors, len(normalized_fft))
    descriptors = normalized_fft[1:n + 1].tolist()

    # Reconstruct from limited descriptors for visualization
    truncated = np.zeros_like(fft_result)
    truncated[:n] = fft_result[:n]
    truncated[-n:] = fft_result[-n:]
    reconstructed = np.fft.ifft(truncated)

    # Create reconstruction visualization
    vis = np.zeros((gray.shape[0], gray.shape[1], 3), dtype=np.uint8)
    recon_pts = np.column_stack([reconstructed.real, reconstructed.imag]).astype(np.int32)
    recon_pts = recon_pts.reshape(-1, 1, 2)
    cv2.drawContours(vis, [recon_pts], -1, (0, 255, 255), 2)
    # Also draw original
    orig_pts = points.astype(np.int32).reshape(-1, 1, 2)
    cv2.drawContours(vis, [orig_pts], -1, (0, 100, 0), 1)

    return {
        "method": "fourier_descriptors",
        "num_descriptors": n,
        "descriptors": [round(d, 6) for d in descriptors[:16]],
        "energy_in_low_freq": round(float(np.sum(normalized_fft[1:n + 1] ** 2) /
                                          (np.sum(normalized_fft[1:] ** 2) + 1e-10) * 100), 2),
        "description": "DFT-based shape descriptors. Low frequencies capture palm shape; high frequencies capture detail.",
        "preview_b64": _encode_preview(vis),
    }


# ══════════════════════════════════════════════════════════
# REGION-BASED FEATURE EXTRACTION
# ══════════════════════════════════════════════════════════

def extract_region_properties(gray: np.ndarray, image_bgr: Optional[np.ndarray] = None) -> Dict:
    """
    Region-Based Analysis using scikit-image regionprops.
    Extracts comprehensive shape and region descriptors:
      - Area, perimeter, Euler number
      - Eccentricity, solidity, extent
      - Orientation, centroid
      - Major/minor axis lengths
      - Aspect ratio, compactness
    """
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Label connected regions
    labeled = label(binary)
    regions = regionprops(labeled)

    if not regions:
        return {"method": "region_properties", "error": "No regions found"}

    # Get the largest region
    largest = max(regions, key=lambda r: r.area)

    # Compute additional derived metrics
    compactness = (largest.perimeter ** 2) / (4 * np.pi * largest.area + 1e-10)
    aspect_ratio = largest.major_axis_length / (largest.minor_axis_length + 1e-10)

    # Visualization with annotations
    if image_bgr is not None:
        vis = image_bgr.copy()
    else:
        vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    # Draw centroid
    cy, cx = largest.centroid
    cv2.circle(vis, (int(cx), int(cy)), 8, (0, 0, 255), -1)
    cv2.circle(vis, (int(cx), int(cy)), 12, (0, 0, 255), 2)

    # Draw bounding box
    minr, minc, maxr, maxc = largest.bbox
    cv2.rectangle(vis, (minc, minr), (maxc, maxr), (0, 255, 0), 2)

    # Draw orientation line
    angle = largest.orientation
    length = largest.major_axis_length / 2
    x1 = int(cx - length * np.cos(angle))
    y1 = int(cy + length * np.sin(angle))
    x2 = int(cx + length * np.cos(angle))
    y2 = int(cy - length * np.sin(angle))
    cv2.line(vis, (x1, y1), (x2, y2), (255, 0, 255), 2)

    return {
        "method": "region_properties",
        "area": int(largest.area),
        "perimeter": round(float(largest.perimeter), 2),
        "euler_number": int(largest.euler_number),
        "eccentricity": round(float(largest.eccentricity), 4),
        "solidity": round(float(largest.solidity), 4),
        "extent": round(float(largest.extent), 4),
        "orientation_deg": round(float(np.degrees(largest.orientation)), 2),
        "centroid": {"x": round(float(cx), 2), "y": round(float(cy), 2)},
        "bbox": {"min_row": int(minr), "min_col": int(minc),
                 "max_row": int(maxr), "max_col": int(maxc)},
        "major_axis_length": round(float(largest.major_axis_length), 2),
        "minor_axis_length": round(float(largest.minor_axis_length), 2),
        "aspect_ratio": round(float(aspect_ratio), 4),
        "compactness": round(float(compactness), 4),
        "equivalent_diameter": round(float(largest.equivalent_diameter), 2),
        "num_regions": len(regions),
        "description": "Comprehensive region descriptors: area, Euler number, eccentricity, solidity, orientation.",
        "preview_b64": _encode_preview(vis),
    }


# ══════════════════════════════════════════════════════════
# TEXTURE FEATURE EXTRACTION (GLCM)
# ══════════════════════════════════════════════════════════

def extract_glcm_features(gray: np.ndarray, distances: list = None,
                           angles: list = None) -> Dict:
    """
    Gray-Level Co-occurrence Matrix (GLCM) Texture Analysis.
    Extracts texture descriptors from the palm at multiple angles:
      - Contrast: measures local intensity variation
      - Correlation: measures linear dependency of gray levels
      - Energy (ASM): measures textural uniformity
      - Homogeneity: measures closeness of distribution to GLCM diagonal

    Multi-angle analysis at 0°, 45°, 90°, 135° provides
    direction-independent texture characterization.
    """
    if distances is None:
        distances = [1, 3, 5]
    if angles is None:
        angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]

    # Quantize to fewer levels for GLCM computation
    quantized = (gray // 4).astype(np.uint8)  # 64 levels

    glcm = graycomatrix(quantized, distances=distances, angles=angles,
                         levels=64, symmetric=True, normed=True)

    # Extract properties
    contrast = graycoprops(glcm, 'contrast')
    correlation = graycoprops(glcm, 'correlation')
    energy = graycoprops(glcm, 'energy')
    homogeneity = graycoprops(glcm, 'homogeneity')

    angle_labels = ["0°", "45°", "90°", "135°"]
    distance_labels = [str(d) for d in distances]

    # Per-angle average across distances
    per_angle = {}
    for j, angle_label in enumerate(angle_labels):
        per_angle[angle_label] = {
            "contrast": round(float(np.mean(contrast[:, j])), 4),
            "correlation": round(float(np.mean(correlation[:, j])), 4),
            "energy": round(float(np.mean(energy[:, j])), 4),
            "homogeneity": round(float(np.mean(homogeneity[:, j])), 4),
        }

    # Overall averages
    overall = {
        "contrast": round(float(np.mean(contrast)), 4),
        "correlation": round(float(np.mean(correlation)), 4),
        "energy": round(float(np.mean(energy)), 4),
        "homogeneity": round(float(np.mean(homogeneity)), 4),
    }

    # Texture classification
    if overall["energy"] > 0.3:
        texture_type = "smooth"
    elif overall["contrast"] > 50:
        texture_type = "rough"
    else:
        texture_type = "medium"

    # Create GLCM heatmap visualization (for distance=1)
    glcm_slice = glcm[:, :, 0, 0]  # distance=1, angle=0
    glcm_vis = _normalize_to_uint8(glcm_slice)
    glcm_vis = cv2.applyColorMap(glcm_vis, cv2.COLORMAP_JET)
    glcm_vis = cv2.resize(glcm_vis, (256, 256), interpolation=cv2.INTER_NEAREST)

    return {
        "method": "glcm_texture",
        "distances": distances,
        "angles_deg": [0, 45, 90, 135],
        "per_angle": per_angle,
        "overall": overall,
        "texture_classification": texture_type,
        "description": "GLCM texture analysis: contrast, correlation, energy, homogeneity at 4 angles.",
        "glcm_heatmap_b64": _encode_preview(glcm_vis),
    }


# ══════════════════════════════════════════════════════════
# COMBINED FEATURE VECTOR
# ══════════════════════════════════════════════════════════

def build_feature_vector(gray: np.ndarray, image_bgr: Optional[np.ndarray] = None) -> Dict:
    """
    Build a structured feature vector combining shape, texture,
    and boundary features for downstream analysis.
    """
    region = extract_region_properties(gray, image_bgr)
    glcm = extract_glcm_features(gray)
    hull = convex_hull_analysis(gray, image_bgr)
    chain = chain_code_representation(gray)

    # Compile numeric feature vector
    vector = []
    vector_labels = []

    # Region features
    if "area" in region:
        for key in ["area", "perimeter", "euler_number", "eccentricity",
                     "solidity", "extent", "aspect_ratio", "compactness"]:
            if key in region:
                vector.append(float(region[key]))
                vector_labels.append(f"region_{key}")

    # GLCM features
    if "overall" in glcm:
        for key in ["contrast", "correlation", "energy", "homogeneity"]:
            vector.append(float(glcm["overall"][key]))
            vector_labels.append(f"glcm_{key}")

    # Hull features
    if "solidity" in hull:
        vector.append(float(hull["solidity"]))
        vector_labels.append("hull_solidity")
        vector.append(float(hull.get("num_significant_defects", 0)))
        vector_labels.append("hull_defects")

    # Chain code dominant direction
    if "dominant_direction" in chain:
        vector.append(float(chain["dominant_direction"]))
        vector_labels.append("chain_dominant_dir")

    return {
        "feature_vector": vector,
        "feature_labels": vector_labels,
        "feature_count": len(vector),
        "description": "Combined feature vector from region, texture, boundary analysis.",
    }


# ══════════════════════════════════════════════════════════
# FULL FEATURE EXTRACTION PIPELINE
# ══════════════════════════════════════════════════════════

def run_full_feature_extraction(gray: np.ndarray,
                                 image_bgr: Optional[np.ndarray] = None) -> Dict:
    """
    Run all feature extraction methods and return comprehensive results.
    """
    results = {}

    # Boundary-based
    results["contours"] = extract_contours(gray, image_bgr)
    results["convex_hull"] = convex_hull_analysis(gray, image_bgr)
    results["chain_code"] = chain_code_representation(gray)
    results["fourier_descriptors"] = fourier_descriptors(gray)

    # Region-based
    results["region_properties"] = extract_region_properties(gray, image_bgr)

    # Texture-based
    results["glcm"] = extract_glcm_features(gray)

    # Combined feature vector
    fv = build_feature_vector(gray, image_bgr)
    results["feature_vector"] = fv

    return {
        "features": results,
        "summary": {
            "boundary_methods": ["contours", "convex_hull", "chain_code", "fourier_descriptors"],
            "region_methods": ["region_properties"],
            "texture_methods": ["glcm"],
            "total_features": fv["feature_count"],
        }
    }
