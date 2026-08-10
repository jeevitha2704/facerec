"""
Face detection stage.

Uses OpenCV's built-in Haar Cascade classifier — a classical, pretrained
detector that ships with OpenCV and needs no training data of your own.
This keeps the "no dataset required" property of the whole pipeline: you
only ever supply enrollment photos of your own students, never a generic
training corpus.
"""
import cv2
import os
from app import config


class FaceDetector:
    def __init__(self):
        cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_alt2.xml")
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            raise RuntimeError(f"Could not load Haar cascade from {cascade_path}")

        eye_cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_eye.xml")
        self.eye_cascade = cv2.CascadeClassifier(eye_cascade_path)

    def detect_faces(self, frame_bgr):
        """
        Returns a list of (x, y, w, h) bounding boxes for every face found in the frame.
        """
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)  # helps with uneven classroom lighting
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=config.CASCADE_SCALE_FACTOR,
            minNeighbors=config.CASCADE_MIN_NEIGHBORS,
            minSize=config.CASCADE_MIN_SIZE,
        )
        return list(faces)

    def detect_eyes(self, face_gray):
        """
        Returns a list of (x, y, w, h) eye boxes within an already-cropped face region.
        Used by the liveness module for blink detection.
        """
        return list(self.eye_cascade.detectMultiScale(face_gray, scaleFactor=1.1, minNeighbors=8))

    @staticmethod
    def crop_and_normalize(frame_bgr, box):
        """
        Crops a face box out of the frame and resizes it to the standard FACE_SIZE
        used everywhere downstream (feature extraction, liveness, storage).
        """
        x, y, w, h = box
        x, y = max(0, x), max(0, y)
        face = frame_bgr[y:y + h, x:x + w]
        if face.size == 0:
            return None
        face = cv2.resize(face, config.FACE_SIZE, interpolation=cv2.INTER_AREA)
        return face
