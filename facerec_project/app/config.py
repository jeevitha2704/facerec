"""
Central configuration for the Face Recognition Attendance System.
Tune these values here instead of hunting through the codebase.
"""
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---- Storage paths ----
KNOWN_FACES_DIR = os.path.join(BASE_DIR, "data", "known_faces")   # raw enrollment images, one subfolder per student
EMBEDDINGS_DIR = os.path.join(BASE_DIR, "data", "embeddings")     # cached feature vectors (npz)
DB_PATH = os.path.join(BASE_DIR, "data", "attendance.db")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
LOGS_DIR = os.path.join(BASE_DIR, "logs")

# ---- Face detection (Haar Cascade — no training data required) ----
CASCADE_MIN_NEIGHBORS = 6
CASCADE_SCALE_FACTOR = 1.1
CASCADE_MIN_SIZE = (80, 80)
FACE_SIZE = (128, 128)   # all faces are resized to this before feature extraction

# ---- HOG feature parameters ----
HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (8, 8)
HOG_CELLS_PER_BLOCK = (2, 2)

# ---- LBP feature parameters ----
LBP_RADIUS = 2
LBP_POINTS = 8 * LBP_RADIUS
LBP_METHOD = "uniform"
LBP_GRID = (8, 8)   # face is split into an 8x8 grid; one LBP histogram per cell, concatenated

# ---- Fusion weighting ----
# Both descriptors are L2-normalized individually before concatenation so neither
# dominates the cosine similarity purely because it has more dimensions.
HOG_WEIGHT = 0.5
LBP_WEIGHT = 0.5

# ---- Matching (cosine similarity, dual threshold) ----
# Score is cosine similarity in [0, 1] after normalization.
CONFIDENT_MATCH_THRESHOLD = 0.82   # >= this -> auto-marked present
AMBIGUOUS_MATCH_THRESHOLD = 0.68   # between this and CONFIDENT -> flagged for manual review
# below AMBIGUOUS_MATCH_THRESHOLD -> rejected / unknown

# ---- Liveness detection (texture-based, reuses the LBP pipeline) ----
# Real skin has a characteristic micro-texture "busyness"; printed photos and
# screens tend to be flatter (lower high-frequency LBP variance) or show a
# moire/blocky pattern. This is a heuristic, not a certified anti-spoof system.
LIVENESS_LBP_VARIANCE_MIN = 0.0009   # reject if texture variance falls below this (too flat/smooth -> likely print/screen)
LIVENESS_BLINK_FRAMES = 15           # number of consecutive frames to watch for a blink
LIVENESS_EAR_THRESHOLD = 0.21        # eye-aspect-ratio style openness threshold (approximate, Haar-eye based)

# ---- Attendance session behaviour ----
DUPLICATE_MARK_COOLDOWN_SECONDS = 300   # don't re-mark the same student within this window

# ---- Camera / streaming ----
CAMERA_INDEX = 0
MOCK_CAMERA_MODE = False  # Set to True to skip physical camera access (useful for cloud/headless environments)
JPEG_QUALITY = 85

os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
os.makedirs(EMBEDDINGS_DIR, exist_ok=True)
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)
