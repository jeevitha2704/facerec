#!/usr/bin/env python3
"""
Enrollment script — this is how you "train" the system with more faces.

Since the pipeline uses HOG+LBP feature matching (not a trained classifier),
there is no model-training step. "Training" here just means: extract and
store a feature vector for every enrollment photo you provide. More photos
per student (different angles/lighting/expressions) -> more gallery entries
-> better matching robustness, since the matcher compares against ALL stored
embeddings and keeps the best score.

USAGE
-----
1. Create a folder per student under data/known_faces/, named however you like:

     data/known_faces/
         22CS101_Jeevitha/
             img1.jpg
             img2.jpg
             img3.jpg
         22CS102_Rupika/
             img1.jpg
             ...

2. Run:
     python enroll.py --roll 22CS101 --name "Jeevitha" --folder data/known_faces/22CS101_Jeevitha

   Or enroll everyone in data/known_faces/ at once (folder name format: ROLLNO_NAME):
     python enroll.py --all

3. Re-run enrollment any time to add more photos for a student — new embeddings
   are appended to their gallery, existing ones are kept.
"""
import argparse
import os
import sys
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app import config
from app.utils import database
from app.utils.face_detector import FaceDetector
from app.utils.feature_extractor import extract_fused_features

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def enroll_from_folder(roll_no: str, name: str, folder: str, detector: FaceDetector):
    student = database.get_student_by_roll(roll_no)
    if student is None:
        student_id = database.add_student(roll_no, name)
        print(f"  [+] Created new student record: {name} ({roll_no})")
    else:
        student_id = student["id"]
        print(f"  [i] Student already exists: {name} ({roll_no}) — adding more embeddings")

    count = 0
    for fname in sorted(os.listdir(folder)):
        ext = os.path.splitext(fname)[1].lower()
        if ext not in IMG_EXTS:
            continue
        img_path = os.path.join(folder, fname)
        frame = cv2.imread(img_path)
        if frame is None:
            print(f"      ! Could not read {fname}, skipping")
            continue

        faces = detector.detect_faces(frame)
        if len(faces) == 0:
            print(f"      ! No face detected in {fname}, skipping")
            continue
        if len(faces) > 1:
            # Pick the largest face — assume enrollment photos are single-subject
            faces = [max(faces, key=lambda b: b[2] * b[3])]

        face_crop = detector.crop_and_normalize(frame, faces[0])
        if face_crop is None:
            continue

        vector = extract_fused_features(face_crop)
        database.add_embedding(student_id, vector, source_image=fname)
        count += 1
        print(f"      + Enrolled feature vector from {fname}")

    print(f"  [OK] {name} ({roll_no}): {count} embedding(s) added.\n")
    return count


def enroll_all(base_dir: str, detector: FaceDetector):
    total = 0
    for entry in sorted(os.listdir(base_dir)):
        full_path = os.path.join(base_dir, entry)
        if not os.path.isdir(full_path):
            continue
        if "_" not in entry:
            print(f"[!] Skipping '{entry}' — expected folder name format ROLLNO_Name")
            continue
        roll_no, name = entry.split("_", 1)
        name = name.replace("_", " ")
        print(f"Enrolling {name} ({roll_no}) from {full_path}")
        total += enroll_from_folder(roll_no, name, full_path, detector)
    print(f"Done. {total} total embeddings added.")


def main():
    parser = argparse.ArgumentParser(description="Enroll student faces into the attendance system")
    parser.add_argument("--roll", help="Student roll number")
    parser.add_argument("--name", help="Student name")
    parser.add_argument("--folder", help="Folder of face photos for this student")
    parser.add_argument("--all", action="store_true", help="Enroll every subfolder under data/known_faces/")
    args = parser.parse_args()

    database.init_db()
    detector = FaceDetector()

    if args.all:
        enroll_all(config.KNOWN_FACES_DIR, detector)
    elif args.roll and args.name and args.folder:
        enroll_from_folder(args.roll, args.name, args.folder, detector)
    else:
        parser.print_help()
        print("\nExample:\n  python enroll.py --roll 22CS101 --name \"Jeevitha\" --folder data/known_faces/22CS101_Jeevitha")
        print("  python enroll.py --all")


if __name__ == "__main__":
    main()
