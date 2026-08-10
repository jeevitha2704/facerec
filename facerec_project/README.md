# Face Recognition Attendance System

A lightweight, real-time face recognition attendance system using **HOG + LBP feature
fusion**, **cosine similarity matching with dual thresholds**, and **texture/blink-based
liveness detection** — built to run on low-cost hardware (Raspberry Pi / Intel NUC tier)
without requiring a large training dataset or GPU.

## How It Works

```
Camera → Face Detection (Haar Cascade) → Liveness Check (texture + blink)
       → HOG+LBP Feature Extraction → Cosine Similarity Match (dual threshold)
       → Log to SQLite (WAL mode) → Excel Report (openpyxl)
```

No deep-learning model is trained. HOG and LBP are hand-crafted descriptors —
"training" the system just means storing feature vectors for your enrolled
students' photos, which the matcher compares new faces against.

## Project Structure

```
facerec_project/
├── app/
│   ├── app.py                 # Flask app: dashboard, video stream, API routes
│   ├── config.py              # All tunable thresholds & paths live here
│   ├── pipeline.py            # Ties detection → liveness → matching → logging together
│   ├── templates/
│   │   └── dashboard.html     # Live dashboard UI
│   └── utils/
│       ├── face_detector.py       # Haar Cascade face + eye detection
│       ├── feature_extractor.py   # HOG + LBP fusion (the core CV technique)
│       ├── matcher.py             # Cosine similarity + dual-threshold logic
│       ├── liveness.py            # Texture + blink based anti-spoofing
│       ├── database.py            # SQLite WAL-mode data layer
│       └── report.py              # Color-coded Excel report generation
├── enroll.py                  # CLI script — how you "train" the system with new faces
├── data/
│   ├── known_faces/            # Put enrollment photos here (one folder per student)
│   └── attendance.db           # Created automatically (SQLite, WAL mode)
├── reports/                    # Generated Excel reports land here
└── requirements.txt
```

## Setup

```bash
cd facerec_project
pip install -r requirements.txt
```

Python 3.10+ recommended. Tested with the versions pinned in `requirements.txt`.

## Step 1 — Enroll Students (this is your "training" step)

Create a folder per student under `data/known_faces/`, named `ROLLNO_Name`:

```
data/known_faces/
    22CS101_Jeevitha/
        img1.jpg
        img2.jpg
        img3.jpg
    22CS102_Rupika/
        img1.jpg
        img2.jpg
```

**Tips for good enrollment photos:**
- 3–6 photos per student, varying lighting, angle, and expression — this is
  exactly what improves matching robustness, since the matcher checks a new
  face against *every* stored embedding and keeps the best score.
- Face should be reasonably front-facing and well-lit in at least a few shots.
- Avoid heavy sunglasses/masks in enrollment photos (the Haar cascade needs to
  see eyes/face structure to detect the face at all).

Then run:

```bash
python enroll.py --all
```

This walks every folder under `data/known_faces/`, detects the face in each
photo, extracts its HOG+LBP feature vector, and stores it in the database.
Re-run this any time you add more photos — it only adds new embeddings, it
never deletes existing ones.

To enroll a single student instead:
```bash
python enroll.py --roll 22CS101 --name "Jeevitha" --folder data/known_faces/22CS101_Jeevitha
```

## Step 2 — Run the Attendance System

```bash
python app/app.py
```

Then open **http://localhost:5000** (or `http://<your-ip>:5000` from another
device on the same network — useful for viewing the dashboard from a phone).

The dashboard shows:
- **Live camera feed** with bounding boxes: green = confident match, amber =
  ambiguous (flagged, not auto-marked — this is the dual-threshold zone for
  look-alike/twin edge cases), red = unknown or spoof suspected
- **Recent recognitions** feed, updating every 3 seconds
- **Download Excel Report** button — generates a color-coded sheet for the day

## Tuning

Everything adjustable lives in `app/config.py`, most importantly:

| Setting | What it controls |
|---|---|
| `CONFIDENT_MATCH_THRESHOLD` / `AMBIGUOUS_MATCH_THRESHOLD` | Where the dual-threshold zones sit. Lower `CONFIDENT` = more auto-marks but more false-positive risk. Raise `AMBIGUOUS` = fewer borderline reviews. |
| `LIVENESS_LBP_VARIANCE_MIN` | How strict the texture-based spoof check is. If real faces are being flagged as spoofs, lower this. If photos are getting through, raise it. |
| `LIVENESS_BLINK_FRAMES` | How many frames the blink check watches before requiring a confirmed blink. |
| `DUPLICATE_MARK_COOLDOWN_SECONDS` | How long before the same student can be marked present again (prevents duplicate log spam as they linger in frame). |
| `CASCADE_MIN_NEIGHBORS`, `CASCADE_SCALE_FACTOR` | Face detection sensitivity vs. false-positive trade-off. |

**If accuracy feels low after enrollment:** it's almost always solved by adding
more enrollment photos per student (different lighting/angle) rather than by
changing thresholds — the matcher is only as good as its gallery.

## Known Limitations (be upfront about these in a viva)

- Liveness detection here is a practical heuristic (texture variance + blink),
  not a certified/production anti-spoofing system — a high-quality video replay
  with visible blinking could potentially bypass it.
- Single-camera, roughly one face tracked per screen-position at a time; not
  yet optimized for simultaneous recognition of a full classroom of faces in
  one frame.
- Haar Cascade detection is sensitive to extreme angles/occlusion — front-facing
  or near-front-facing enrollment and capture works best.

## Future Work (see project report for full discussion)

- Swap LBP for a pretrained deep embedding (e.g. dlib ResNet) as an optional
  high-accuracy mode — no new training data required.
- Adaptive tier-switching between this lightweight mode and a deep-embedding
  mode based on available deployment hardware.
- Multi-face-per-frame optimization for full-classroom scans.
