"""
Phase 3 — Compression Engine
==============================
Implements image compression techniques from Unit 4:

  - JPEG Compression Benchmarking (lossy, quality sweep)
  - Run Length Encoding (RLE) for binary palm masks
  - Huffman Coding for compact feature serialization
  - Scalar & Vector Quantization for feature compression
  - Compression ratio vs quality analytics
"""

import cv2
import numpy as np
import base64
import heapq
import json
from typing import Dict, Tuple, List, Optional
from collections import Counter


def _encode_preview(image: np.ndarray, quality: int = 80) -> str:
    _, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf).decode("utf-8")


def _normalize_to_uint8(img: np.ndarray) -> np.ndarray:
    mn, mx = img.min(), img.max()
    if mx - mn == 0:
        return np.zeros_like(img, dtype=np.uint8)
    return ((img - mn) / (mx - mn) * 255).astype(np.uint8)


# ══════════════════════════════════════════════════════════
# JPEG COMPRESSION BENCHMARKING
# ══════════════════════════════════════════════════════════

def jpeg_benchmark(gray: np.ndarray,
                    qualities: list = None) -> Dict:
    """
    JPEG Compression Benchmarking.
    Compresses the image at multiple quality levels and measures:
      - Compressed size (bytes)
      - Compression ratio
      - MSE (Mean Squared Error)
      - PSNR (Peak Signal-to-Noise Ratio)
      - SSIM approximation

    Demonstrates the tradeoff between file size and image quality.
    """
    if qualities is None:
        qualities = [10, 25, 50, 75, 90, 95, 100]

    original_size = gray.nbytes
    results = []

    for q in qualities:
        # Compress
        _, buf = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, q])
        compressed_size = len(buf)

        # Decompress
        decoded = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)

        # Quality metrics
        mse = float(np.mean((gray.astype(np.float64) - decoded.astype(np.float64)) ** 2))
        psnr = 10 * np.log10(255 ** 2 / (mse + 1e-10)) if mse > 0 else float('inf')

        ratio = original_size / (compressed_size + 1)

        results.append({
            "quality": q,
            "compressed_bytes": compressed_size,
            "compression_ratio": round(float(ratio), 2),
            "mse": round(mse, 4),
            "psnr_db": round(float(psnr), 2),
            "size_reduction_pct": round((1 - compressed_size / original_size) * 100, 2),
            "preview_b64": _encode_preview(decoded, quality=95),
        })

    # Find optimal quality (best PSNR:ratio tradeoff)
    optimal = max(results, key=lambda r: r["psnr_db"] / (r["compression_ratio"] + 1))

    return {
        "method": "jpeg_benchmark",
        "original_size_bytes": original_size,
        "image_dimensions": list(gray.shape),
        "quality_sweep": results,
        "optimal_quality": optimal["quality"],
        "description": "JPEG compression sweep analyzing quality vs size tradeoff.",
    }


# ══════════════════════════════════════════════════════════
# RUN LENGTH ENCODING (RLE)
# ══════════════════════════════════════════════════════════

def run_length_encode(binary_mask: np.ndarray) -> Dict:
    """
    Run Length Encoding for binary palm masks.
    Encodes consecutive runs of 0s and 1s as (value, length) pairs.
    Highly efficient for binary images with large uniform regions.
    """
    flat = binary_mask.flatten()
    original_bits = len(flat) * 8  # 8 bits per pixel

    # Encode runs
    runs = []
    current_val = flat[0]
    count = 1

    for i in range(1, len(flat)):
        if flat[i] == current_val:
            count += 1
        else:
            runs.append((int(current_val), count))
            current_val = flat[i]
            count = 1
    runs.append((int(current_val), count))

    # Compute compressed size
    # Each run needs: 1 bit for value + ceil(log2(count)) bits for length
    compressed_bits = 0
    for val, length in runs:
        compressed_bits += 1 + max(1, int(np.ceil(np.log2(length + 1))))

    compression_ratio = original_bits / (compressed_bits + 1)

    # Run statistics
    run_lengths = [r[1] for r in runs]
    fg_runs = [r[1] for r in runs if r[0] > 0]
    bg_runs = [r[1] for r in runs if r[0] == 0]

    return {
        "method": "rle",
        "original_size_bits": original_bits,
        "compressed_size_bits": compressed_bits,
        "compression_ratio": round(float(compression_ratio), 2),
        "total_runs": len(runs),
        "avg_run_length": round(float(np.mean(run_lengths)), 2),
        "max_run_length": int(max(run_lengths)),
        "foreground_runs": len(fg_runs),
        "background_runs": len(bg_runs),
        "sample_runs": [(v, l) for v, l in runs[:20]],  # First 20 runs
        "description": "RLE encoding of binary mask: consecutive pixel runs compressed to (value, length) pairs.",
    }


# ══════════════════════════════════════════════════════════
# HUFFMAN CODING
# ══════════════════════════════════════════════════════════

class _HuffmanNode:
    def __init__(self, value, freq, left=None, right=None):
        self.value = value
        self.freq = freq
        self.left = left
        self.right = right

    def __lt__(self, other):
        return self.freq < other.freq


def _build_huffman_codes(root, prefix="", codes=None):
    if codes is None:
        codes = {}
    if root is None:
        return codes
    if root.value is not None:
        codes[root.value] = prefix if prefix else "0"
    _build_huffman_codes(root.left, prefix + "0", codes)
    _build_huffman_codes(root.right, prefix + "1", codes)
    return codes


def huffman_encode(gray: np.ndarray) -> Dict:
    """
    Huffman Coding for compact feature serialization.
    Builds an optimal prefix-free binary code based on pixel
    intensity frequencies. More frequent values get shorter codes.
    """
    flat = gray.flatten()
    freq_counter = Counter(flat)
    original_bits = len(flat) * 8

    # Build Huffman tree
    heap = [_HuffmanNode(value=v, freq=f) for v, f in freq_counter.items()]
    heapq.heapify(heap)

    if len(heap) == 1:
        # Single unique value
        codes = {heap[0].value: "0"}
    else:
        while len(heap) > 1:
            left = heapq.heappop(heap)
            right = heapq.heappop(heap)
            merged = _HuffmanNode(value=None, freq=left.freq + right.freq,
                                   left=left, right=right)
            heapq.heappush(heap, merged)

        root = heap[0]
        codes = _build_huffman_codes(root)

    # Compute compressed size
    compressed_bits = sum(len(codes[v]) * f for v, f in freq_counter.items())
    compression_ratio = original_bits / (compressed_bits + 1)

    # Average code length
    avg_code_length = compressed_bits / len(flat)

    # Entropy (theoretical minimum)
    total_pixels = len(flat)
    entropy = -sum(
        (f / total_pixels) * np.log2(f / total_pixels + 1e-10)
        for f in freq_counter.values()
    )

    # Code table (top 20 most frequent)
    sorted_codes = sorted(codes.items(), key=lambda x: freq_counter[x[0]], reverse=True)
    code_table = [
        {
            "value": int(v),
            "frequency": int(freq_counter[v]),
            "code": c,
            "code_length": len(c),
        }
        for v, c in sorted_codes[:20]
    ]

    return {
        "method": "huffman",
        "original_size_bits": original_bits,
        "compressed_size_bits": compressed_bits,
        "compression_ratio": round(float(compression_ratio), 2),
        "unique_values": len(freq_counter),
        "avg_code_length": round(float(avg_code_length), 4),
        "entropy": round(float(entropy), 4),
        "efficiency": round(float(entropy / (avg_code_length + 1e-10) * 100), 2),
        "code_table": code_table,
        "description": "Huffman coding: optimal variable-length prefix codes based on intensity frequency.",
    }


# ══════════════════════════════════════════════════════════
# SCALAR & VECTOR QUANTIZATION
# ══════════════════════════════════════════════════════════

def scalar_quantization(gray: np.ndarray,
                         levels_list: list = None) -> Dict:
    """
    Scalar Quantization for feature compression.
    Reduces the number of intensity levels by mapping pixel values
    to the nearest quantization level.
    """
    if levels_list is None:
        levels_list = [4, 8, 16, 32, 64, 128]

    original_entropy = _compute_entropy(gray)
    results = []

    for num_levels in levels_list:
        # Uniform quantization
        step = 256 / num_levels
        quantized = (np.floor(gray / step) * step + step / 2).astype(np.uint8)

        # Quality metrics
        mse = float(np.mean((gray.astype(np.float64) - quantized.astype(np.float64)) ** 2))
        psnr = 10 * np.log10(255 ** 2 / (mse + 1e-10)) if mse > 0 else float('inf')
        quant_entropy = _compute_entropy(quantized)
        bits_per_pixel = np.ceil(np.log2(num_levels + 1))

        results.append({
            "levels": num_levels,
            "bits_per_pixel": round(float(bits_per_pixel), 1),
            "mse": round(mse, 4),
            "psnr_db": round(float(psnr), 2),
            "entropy": round(float(quant_entropy), 4),
            "compression_ratio": round(8 / float(bits_per_pixel), 2),
            "preview_b64": _encode_preview(quantized),
        })

    return {
        "method": "scalar_quantization",
        "original_entropy": round(float(original_entropy), 4),
        "quantization_results": results,
        "description": "Uniform scalar quantization reducing intensity levels for feature compression.",
    }


def vector_quantization(gray: np.ndarray, block_size: int = 4,
                         codebook_sizes: list = None) -> Dict:
    """
    Vector Quantization for feature compression.
    Divides image into blocks (vectors) and maps each block to the
    nearest codeword from a learned codebook (using k-means).
    """
    if codebook_sizes is None:
        codebook_sizes = [16, 64, 256]

    h, w = gray.shape
    # Pad image
    ph = (block_size - h % block_size) % block_size
    pw = (block_size - w % block_size) % block_size
    padded = cv2.copyMakeBorder(gray, 0, ph, 0, pw, cv2.BORDER_REFLECT)

    # Extract blocks as vectors
    blocks = []
    for i in range(0, padded.shape[0], block_size):
        for j in range(0, padded.shape[1], block_size):
            block = padded[i:i + block_size, j:j + block_size].flatten()
            blocks.append(block)

    blocks = np.array(blocks, dtype=np.float32)
    total_blocks = len(blocks)
    vector_dim = block_size * block_size

    results = []
    for k in codebook_sizes:
        if k > total_blocks:
            continue
        # K-means clustering for codebook
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        _, labels, centers = cv2.kmeans(blocks, k, None, criteria, 3,
                                         cv2.KMEANS_PP_CENTERS)

        # Reconstruct
        reconstructed_blocks = centers[labels.flatten()]
        rec_padded = np.zeros_like(padded, dtype=np.float32)
        idx = 0
        for i in range(0, padded.shape[0], block_size):
            for j in range(0, padded.shape[1], block_size):
                rec_padded[i:i + block_size, j:j + block_size] = \
                    reconstructed_blocks[idx].reshape(block_size, block_size)
                idx += 1

        rec_image = np.clip(rec_padded[:h, :w], 0, 255).astype(np.uint8)

        # Metrics
        mse = float(np.mean((gray.astype(np.float64) - rec_image.astype(np.float64)) ** 2))
        psnr = 10 * np.log10(255 ** 2 / (mse + 1e-10)) if mse > 0 else float('inf')

        # Compression: each block needs log2(k) bits instead of block_size² × 8 bits
        bits_per_block_original = vector_dim * 8
        bits_per_block_compressed = np.ceil(np.log2(k + 1))
        codebook_bits = k * vector_dim * 8
        total_compressed = total_blocks * bits_per_block_compressed + codebook_bits
        total_original = total_blocks * bits_per_block_original
        ratio = total_original / (total_compressed + 1)

        results.append({
            "codebook_size": k,
            "compression_ratio": round(float(ratio), 2),
            "mse": round(mse, 4),
            "psnr_db": round(float(psnr), 2),
            "bits_per_block": round(float(bits_per_block_compressed), 1),
            "preview_b64": _encode_preview(rec_image),
        })

    return {
        "method": "vector_quantization",
        "block_size": block_size,
        "vector_dim": vector_dim,
        "total_blocks": total_blocks,
        "codebook_results": results,
        "description": "Vector quantization: block-wise k-means codebook compression.",
    }


def _compute_entropy(image: np.ndarray) -> float:
    """Compute Shannon entropy of an image."""
    hist = cv2.calcHist([image], [0], None, [256], [0, 256]).flatten()
    hist = hist / (hist.sum() + 1e-10)
    nonzero = hist[hist > 0]
    return float(-np.sum(nonzero * np.log2(nonzero)))


# ══════════════════════════════════════════════════════════
# FULL COMPRESSION PIPELINE
# ══════════════════════════════════════════════════════════

def run_all_compression(gray: np.ndarray,
                         binary_mask: Optional[np.ndarray] = None) -> Dict:
    """
    Run all compression methods and return comprehensive analytics.
    """
    results = {}

    # JPEG benchmarking
    results["jpeg"] = jpeg_benchmark(gray)

    # RLE (on binary mask if available, otherwise threshold)
    if binary_mask is None:
        _, binary_mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    results["rle"] = run_length_encode(binary_mask)

    # Huffman coding
    results["huffman"] = huffman_encode(gray)

    # Scalar quantization
    results["scalar_quantization"] = scalar_quantization(gray)

    # Vector quantization
    results["vector_quantization"] = vector_quantization(gray)

    return {
        "compression": results,
        "summary": {
            "methods": ["JPEG", "RLE", "Huffman", "Scalar Quantization", "Vector Quantization"],
            "description": "Compression benchmarking: lossy (JPEG, VQ) and lossless (RLE, Huffman) methods.",
        }
    }
