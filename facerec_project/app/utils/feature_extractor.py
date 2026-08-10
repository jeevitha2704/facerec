"""
Feature extraction: HOG + LBP fusion.

HOG (Histogram of Oriented Gradients) captures the *structural/shape* information
of a face — the edges of the eyes, nose, jawline. LBP (Local Binary Patterns)
captures the *textural* information — skin micro-texture, which HOG ignores.

Neither descriptor needs any training data: both are hand-crafted, deterministic
transforms of a single image. That is what keeps the whole pipeline "trainable"
by simply dropping enrollment photos into a folder, with no model-fitting step.

The two vectors are each L2-normalized on their own before concatenation so
that one descriptor's larger dimensionality doesn't dominate the fused vector.
"""
import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern
from app import config


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    if norm < 1e-8:
        return vec
    return vec / norm


def extract_hog(face_gray: np.ndarray) -> np.ndarray:
    features = hog(
        face_gray,
        orientations=config.HOG_ORIENTATIONS,
        pixels_per_cell=config.HOG_PIXELS_PER_CELL,
        cells_per_block=config.HOG_CELLS_PER_BLOCK,
        block_norm="L2-Hys",
        feature_vector=True,
    )
    return _l2_normalize(features.astype(np.float32))


def extract_lbp(face_gray: np.ndarray) -> np.ndarray:
    """
    Computes a grid-based LBP histogram: the face is split into a grid of cells
    (config.LBP_GRID), a uniform-LBP histogram is computed per cell, and all
    per-cell histograms are concatenated. This preserves *where* on the face a
    texture pattern occurs, not just the overall texture distribution.
    """
    lbp_map = local_binary_pattern(
        face_gray, P=config.LBP_POINTS, R=config.LBP_RADIUS, method=config.LBP_METHOD
    )
    n_bins = int(config.LBP_POINTS + 2)  # uniform LBP has P+2 distinct patterns

    grid_rows, grid_cols = config.LBP_GRID
    h, w = lbp_map.shape
    cell_h, cell_w = h // grid_rows, w // grid_cols

    histograms = []
    for r in range(grid_rows):
        for c in range(grid_cols):
            cell = lbp_map[r * cell_h:(r + 1) * cell_h, c * cell_w:(c + 1) * cell_w]
            hist, _ = np.histogram(cell, bins=n_bins, range=(0, n_bins), density=True)
            histograms.append(hist)

    flat = np.concatenate(histograms).astype(np.float32)
    return _l2_normalize(flat)


def extract_fused_features(face_bgr: np.ndarray) -> np.ndarray:
    """
    Main entry point: takes a cropped, normalized BGR face image (config.FACE_SIZE)
    and returns a single fused feature vector combining HOG + LBP.
    """
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    hog_vec = extract_hog(gray) * config.HOG_WEIGHT
    lbp_vec = extract_lbp(gray) * config.LBP_WEIGHT

    fused = np.concatenate([hog_vec, lbp_vec])
    return _l2_normalize(fused)


def texture_variance(face_bgr: np.ndarray) -> float:
    """
    Used by the liveness module. Real skin has more high-frequency micro-texture
    than a printed photo or a screen replay, which tends to look flatter or show
    a blocky/moire pattern under the same LBP transform. This returns the
    normalized variance of the LBP histogram as a proxy for "how much genuine
    texture busyness" is present.
    """
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    lbp_map = local_binary_pattern(gray, P=config.LBP_POINTS, R=config.LBP_RADIUS, method=config.LBP_METHOD)
    n_bins = int(config.LBP_POINTS + 2)
    hist, _ = np.histogram(lbp_map, bins=n_bins, range=(0, n_bins), density=True)
    return float(np.var(hist))
