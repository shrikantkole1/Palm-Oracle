"""
Phase 3 — Transform Domain Processing Engine
===============================================
Implements transform-domain techniques from Unit 6:

  - Discrete Fourier Transform (DFT): frequency analysis & noise suppression
  - Discrete Cosine Transform (DCT): compact feature encoding
  - Affine Transformations: rotation correction & palm alignment
  - Singular Value Decomposition (SVD): dimensionality reduction
"""

import cv2
import numpy as np
import base64
from typing import Dict, Tuple, Optional


def _encode_preview(image: np.ndarray, quality: int = 80) -> str:
    _, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf).decode("utf-8")


def _normalize_to_uint8(img: np.ndarray) -> np.ndarray:
    mn, mx = img.min(), img.max()
    if mx - mn == 0:
        return np.zeros_like(img, dtype=np.uint8)
    return ((img - mn) / (mx - mn) * 255).astype(np.uint8)


# ══════════════════════════════════════════════════════════
# DISCRETE FOURIER TRANSFORM (DFT)
# ══════════════════════════════════════════════════════════

def dft_analysis(gray: np.ndarray) -> Dict:
    """
    Discrete Fourier Transform for frequency analysis.

    Converts image to frequency domain to:
    1. Visualize frequency spectrum (magnitude + phase)
    2. Identify dominant frequencies (palm line patterns)
    3. Perform frequency-domain noise suppression

    Low frequencies = smooth regions (palm surface)
    High frequencies = edges (palm lines, ridges)
    """
    # Optimal DFT size
    rows, cols = gray.shape
    m = cv2.getOptimalDFTSize(rows)
    n = cv2.getOptimalDFTSize(cols)
    padded = cv2.copyMakeBorder(gray, 0, m - rows, 0, n - cols,
                                 cv2.BORDER_CONSTANT, value=0)

    # Apply DFT
    dft = cv2.dft(padded.astype(np.float32), flags=cv2.DFT_COMPLEX_OUTPUT)
    dft_shift = np.fft.fftshift(dft)

    # Magnitude spectrum (log scale)
    magnitude = cv2.magnitude(dft_shift[:, :, 0], dft_shift[:, :, 1])
    magnitude_log = np.log1p(magnitude)
    magnitude_vis = _normalize_to_uint8(magnitude_log)

    # Phase spectrum
    phase = cv2.phase(dft_shift[:, :, 0], dft_shift[:, :, 1])
    phase_vis = _normalize_to_uint8(phase)

    # Frequency domain noise suppression (low-pass filter)
    crow, ccol = m // 2, n // 2
    radius = min(crow, ccol) // 3
    mask = np.zeros((m, n, 2), np.float32)
    cv2.circle(mask[:, :, 0], (ccol, crow), radius, 1, -1)
    cv2.circle(mask[:, :, 1], (ccol, crow), radius, 1, -1)

    filtered_dft = dft_shift * mask
    filtered_shift = np.fft.ifftshift(filtered_dft)
    reconstructed = cv2.idft(filtered_shift)
    reconstructed = cv2.magnitude(reconstructed[:, :, 0], reconstructed[:, :, 1])
    reconstructed = reconstructed[:rows, :cols]
    reconstructed_vis = _normalize_to_uint8(reconstructed)

    # Frequency energy distribution
    total_energy = float(np.sum(magnitude ** 2))
    center_region = magnitude[crow - radius:crow + radius, ccol - radius:ccol + radius]
    low_freq_energy = float(np.sum(center_region ** 2))
    high_freq_energy = total_energy - low_freq_energy

    return {
        "method": "dft",
        "image_size": [rows, cols],
        "optimal_dft_size": [m, n],
        "lp_filter_radius": radius,
        "frequency_energy": {
            "total": round(total_energy, 2),
            "low_frequency_pct": round(low_freq_energy / (total_energy + 1e-10) * 100, 2),
            "high_frequency_pct": round(high_freq_energy / (total_energy + 1e-10) * 100, 2),
        },
        "description": "DFT frequency analysis with log-magnitude spectrum and low-pass noise suppression.",
        "magnitude_spectrum_b64": _encode_preview(magnitude_vis),
        "phase_spectrum_b64": _encode_preview(phase_vis),
        "filtered_b64": _encode_preview(reconstructed_vis),
    }


# ══════════════════════════════════════════════════════════
# DISCRETE COSINE TRANSFORM (DCT)
# ══════════════════════════════════════════════════════════

def dct_analysis(gray: np.ndarray, block_size: int = 8) -> Dict:
    """
    Discrete Cosine Transform for compact feature encoding.

    DCT concentrates energy in a few low-frequency coefficients,
    making it ideal for compact representation (used in JPEG).
    Applied block-wise (8×8) similar to JPEG compression.
    """
    h, w = gray.shape
    # Pad to multiple of block_size
    ph = (block_size - h % block_size) % block_size
    pw = (block_size - w % block_size) % block_size
    padded = cv2.copyMakeBorder(gray, 0, ph, 0, pw, cv2.BORDER_REFLECT)
    ph_new, pw_new = padded.shape

    # Apply block-wise DCT
    dct_image = np.zeros_like(padded, dtype=np.float32)
    for i in range(0, ph_new, block_size):
        for j in range(0, pw_new, block_size):
            block = padded[i:i + block_size, j:j + block_size].astype(np.float32)
            dct_image[i:i + block_size, j:j + block_size] = cv2.dct(block)

    # Full-image DCT for spectrum visualization
    full_dct = cv2.dct(padded.astype(np.float32))
    full_dct_vis = _normalize_to_uint8(np.log1p(np.abs(full_dct)))

    # Energy compaction analysis
    sorted_coeffs = np.sort(np.abs(full_dct.flatten()))[::-1]
    total_energy = float(np.sum(sorted_coeffs ** 2))

    # Find how many coefficients hold 90%, 95%, 99% energy
    cumulative = np.cumsum(sorted_coeffs ** 2)
    total_coeffs = len(sorted_coeffs)
    pct_90 = int(np.searchsorted(cumulative, total_energy * 0.90)) + 1
    pct_95 = int(np.searchsorted(cumulative, total_energy * 0.95)) + 1
    pct_99 = int(np.searchsorted(cumulative, total_energy * 0.99)) + 1

    # Reconstruct from top-N coefficients
    top_n = pct_95
    reconstructed_dct = full_dct.copy()
    threshold = sorted_coeffs[min(top_n, len(sorted_coeffs) - 1)]
    reconstructed_dct[np.abs(reconstructed_dct) < threshold] = 0
    reconstructed = cv2.idct(reconstructed_dct)[:h, :w]
    reconstructed_vis = np.clip(reconstructed, 0, 255).astype(np.uint8)

    # Extract top DCT coefficients as features
    top_features = sorted_coeffs[:32].tolist()

    return {
        "method": "dct",
        "block_size": block_size,
        "total_coefficients": total_coeffs,
        "energy_compaction": {
            "coeffs_for_90pct": pct_90,
            "coeffs_for_95pct": pct_95,
            "coeffs_for_99pct": pct_99,
            "compression_ratio_95pct": round(total_coeffs / (pct_95 + 1), 2),
        },
        "top_32_coefficients": [round(float(c), 2) for c in top_features],
        "description": "Block-wise DCT with energy compaction analysis. Shows how few coefficients capture most information.",
        "dct_spectrum_b64": _encode_preview(full_dct_vis),
        "reconstructed_95pct_b64": _encode_preview(reconstructed_vis),
    }


# ══════════════════════════════════════════════════════════
# AFFINE TRANSFORMATIONS
# ══════════════════════════════════════════════════════════

def affine_correction(gray: np.ndarray, image_bgr: Optional[np.ndarray] = None) -> Dict:
    """
    Affine Transformations for palm rotation correction and alignment.

    Steps:
    1. Detect palm orientation from largest contour
    2. Compute rotation angle to align palm vertically
    3. Apply affine rotation matrix
    4. Demonstrate scaling and translation corrections
    """
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    h, w = gray.shape
    center = (w // 2, h // 2)

    if contours:
        largest = max(contours, key=cv2.contourArea)
        if len(largest) >= 5:
            ellipse = cv2.fitEllipse(largest)
            angle = ellipse[1][0] < ellipse[1][1]
            rotation_angle = ellipse[2]
            # Correct to vertical alignment
            if angle:
                correction = -(rotation_angle - 90)
            else:
                correction = -rotation_angle
        else:
            correction = 0.0
            rotation_angle = 0.0
    else:
        correction = 0.0
        rotation_angle = 0.0

    # Rotation matrix
    M_rotation = cv2.getRotationMatrix2D(center, correction, 1.0)
    rotated = cv2.warpAffine(gray, M_rotation, (w, h), borderMode=cv2.BORDER_REFLECT)

    # Scaling demo (1.2x)
    M_scale = cv2.getRotationMatrix2D(center, 0, 1.2)
    scaled = cv2.warpAffine(gray, M_scale, (w, h), borderMode=cv2.BORDER_REFLECT)

    # Translation demo
    tx, ty = 20, 15
    M_translate = np.float32([[1, 0, tx], [0, 1, ty]])
    translated = cv2.warpAffine(gray, M_translate, (w, h), borderMode=cv2.BORDER_REFLECT)

    # Shear demo
    shear = 0.1
    M_shear = np.float32([[1, shear, 0], [0, 1, 0]])
    sheared = cv2.warpAffine(gray, M_shear, (w, h), borderMode=cv2.BORDER_REFLECT)

    return {
        "method": "affine_transforms",
        "detected_angle": round(float(rotation_angle), 2),
        "correction_angle": round(float(correction), 2),
        "rotation_matrix": M_rotation.tolist(),
        "transformations": {
            "rotation": {
                "description": f"Rotation correction by {round(float(correction), 1)}° for vertical alignment.",
                "preview_b64": _encode_preview(rotated),
            },
            "scaling": {
                "description": "1.2× scale transformation demonstration.",
                "scale_factor": 1.2,
                "preview_b64": _encode_preview(scaled),
            },
            "translation": {
                "description": f"Translation by ({tx}, {ty}) pixels.",
                "tx": tx, "ty": ty,
                "preview_b64": _encode_preview(translated),
            },
            "shear": {
                "description": f"Horizontal shear with factor {shear}.",
                "shear_factor": shear,
                "preview_b64": _encode_preview(sheared),
            },
        },
        "description": "Affine transformations for palm alignment: rotation, scale, translate, shear.",
        "preview_b64": _encode_preview(rotated),
    }


# ══════════════════════════════════════════════════════════
# SINGULAR VALUE DECOMPOSITION (SVD)
# ══════════════════════════════════════════════════════════

def svd_analysis(gray: np.ndarray, rank_percentages: list = None) -> Dict:
    """
    Singular Value Decomposition for dimensionality reduction
    and feature optimization.

    SVD decomposes the image: A = U · Σ · V^T
    - Singular values represent importance of each component
    - Low-rank approximations capture essential structure
    - Used for feature compression and noise reduction
    """
    if rank_percentages is None:
        rank_percentages = [5, 10, 25, 50]

    img_float = gray.astype(np.float64)
    U, S, Vt = np.linalg.svd(img_float, full_matrices=False)

    total_energy = float(np.sum(S ** 2))
    full_rank = len(S)

    # Cumulative energy
    cumulative_energy = np.cumsum(S ** 2) / total_energy * 100

    # Find rank for 90%, 95%, 99% energy
    rank_90 = int(np.searchsorted(cumulative_energy, 90)) + 1
    rank_95 = int(np.searchsorted(cumulative_energy, 95)) + 1
    rank_99 = int(np.searchsorted(cumulative_energy, 99)) + 1

    # Reconstructions at different ranks
    reconstructions = {}
    for pct in rank_percentages:
        k = max(1, int(full_rank * pct / 100))
        recon = U[:, :k] @ np.diag(S[:k]) @ Vt[:k, :]
        recon_vis = np.clip(recon, 0, 255).astype(np.uint8)
        energy_captured = float(cumulative_energy[min(k - 1, len(cumulative_energy) - 1)])
        mse = float(np.mean((img_float - recon) ** 2))
        psnr = 10 * np.log10(255 ** 2 / (mse + 1e-10))

        reconstructions[f"rank_{pct}pct"] = {
            "rank": k,
            "percentage": pct,
            "energy_captured": round(energy_captured, 2),
            "mse": round(mse, 2),
            "psnr_db": round(float(psnr), 2),
            "compression_ratio": round(float(full_rank) / k, 2),
            "preview_b64": _encode_preview(recon_vis),
        }

    # Singular value spectrum (first 50)
    sv_spectrum = [round(float(s), 2) for s in S[:50]]

    # SVD-based feature vector (top singular values normalized)
    svd_features = (S[:32] / (S[0] + 1e-10)).tolist()

    return {
        "method": "svd",
        "full_rank": full_rank,
        "energy_ranks": {
            "rank_for_90pct": rank_90,
            "rank_for_95pct": rank_95,
            "rank_for_99pct": rank_99,
        },
        "singular_value_spectrum": sv_spectrum,
        "svd_features": [round(float(f), 6) for f in svd_features],
        "reconstructions": reconstructions,
        "description": "SVD decomposition A = UΣV^T for dimensionality reduction and feature extraction.",
    }


# ══════════════════════════════════════════════════════════
# FULL TRANSFORM PIPELINE
# ══════════════════════════════════════════════════════════

def run_all_transforms(gray: np.ndarray,
                        image_bgr: Optional[np.ndarray] = None) -> Dict:
    """
    Run all transform-domain processing and return results.
    """
    results = {}

    results["dft"] = dft_analysis(gray)
    results["dct"] = dct_analysis(gray)
    results["affine"] = affine_correction(gray, image_bgr)
    results["svd"] = svd_analysis(gray)

    return {
        "transforms": results,
        "summary": {
            "methods": ["DFT", "DCT", "Affine", "SVD"],
            "description": "Transform-domain processing: frequency analysis, compact encoding, alignment, dimensionality reduction.",
        }
    }
