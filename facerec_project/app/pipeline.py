"""
Ties every stage together for a single video frame:

  capture -> detect -> [per face: liveness check -> HOG+LBP features -> match -> log]
      -> draw overlays -> encode as JPEG for MJPEG streaming

This module is deliberately the only place that knows about the *order* of
operations, so the app.py Flask routes stay thin.
"""
import time
import cv2
import numpy as np
from app import config
from app.utils.face_detector import FaceDetector
from app.utils.feature_extractor import extract_fused_features
from app.utils.matcher import match_face
from app.utils.liveness import LivenessChecker
from app.utils import database

STATUS_COLORS = {
    "confident": (60, 180, 75),     # green (BGR)
    "ambiguous": (0, 191, 255),     # amber
    "rejected": (60, 60, 220),      # red
    "spoof": (0, 0, 255),           # bright red
}


class AttendancePipeline:
    def __init__(self):
        self.detector = FaceDetector()
        self._liveness_by_track = {}   # naive per-position liveness state; fine for a single-camera demo
        self.recent_events = []        # small in-memory feed for the dashboard, most recent first
        self.last_raw_frame = None     # caches the latest raw video frame for on-demand capture

    def _liveness_for_box(self, box):
        # Coarse tracking: reuse liveness state for a face box in roughly the
        # same screen position across frames, so blink history can accumulate.
        key = (round(box[0] / 40), round(box[1] / 40))
        if key not in self._liveness_by_track:
            self._liveness_by_track[key] = LivenessChecker(self.detector)
        return self._liveness_by_track[key]

    def process_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        self.last_raw_frame = frame_bgr.copy()  # Cache raw frame
        gallery = database.load_gallery()
        faces = self.detector.detect_faces(frame_bgr)

        for box in faces:
            x, y, w, h = box
            face_crop = self.detector.crop_and_normalize(frame_bgr, box)
            if face_crop is None:
                continue
            face_gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)

            checker = self._liveness_for_box(box)
            liveness = checker.is_live(face_crop, face_gray)

            if not liveness["live"]:
                label = "Spoof suspected"
                color = STATUS_COLORS["spoof"]
                cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame_bgr, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
                continue

            query_vec = extract_fused_features(face_crop)
            result = match_face(query_vec, gallery)
            color = STATUS_COLORS[result.status]

            if result.status in ("confident", "ambiguous"):
                label = f"{result.student_name} ({result.score:.2f})"
                if result.status == "ambiguous":
                    label += " - review"
                    if result.runner_up_name:
                        label += f" [vs {result.runner_up_name}]"

                cooldown_ok = not database.already_marked_recently(
                    result.student_id, config.DUPLICATE_MARK_COOLDOWN_SECONDS
                )
                if cooldown_ok:
                    database.mark_attendance(
                        result.student_id, result.student_name, result.status,
                        result.score, liveness["texture_variance"],
                    )
                    self.recent_events.insert(0, {
                        "name": result.student_name,
                        "status": result.status,
                        "score": round(result.score, 3),
                        "time": time.strftime("%H:%M:%S"),
                    })
                    self.recent_events = self.recent_events[:25]
            else:
                label = "Unknown"

            cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame_bgr, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        return frame_bgr


def mjpeg_mock_generator(pipeline: AttendancePipeline):
    width, height = 640, 480
    frame_count = 0
    
    box_w, box_h = 160, 160
    box_x, box_y = 240, 160
    dx, dy = 4, 3
    
    state = "scanning"  # "scanning" | "matched"
    match_timer = 0
    matched_student = None
    matched_score = 0.0
    matched_status = ""
    grid_size = 40
    
    while True:
        # 1. Base dark navy canvas
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :] = (30, 20, 15)  # BGR
        
        # Background tech grid
        for x in range(0, width, grid_size):
            cv2.line(frame, (x, 0), (x, height), (40, 30, 25), 1)
        for y in range(0, height, grid_size):
            cv2.line(frame, (0, y), (width, y), (40, 30, 25), 1)
            
        # Tech HUD central ring
        cv2.circle(frame, (width // 2, height // 2), 180, (50, 40, 30), 1)
        cv2.circle(frame, (width // 2, height // 2), 182, (50, 40, 30), 1)
        
        # Animated laser scan line
        scan_y = int((np.sin(frame_count * 0.05) + 1.0) * 0.5 * height)
        cv2.line(frame, (0, scan_y), (width, scan_y), (100, 80, 50), 1)
        
        # 2. Update/Bounce box coordinates
        if state == "scanning":
            box_x += dx
            box_y += dy
            if box_x < 40 or box_x + box_w > width - 40:
                dx = -dx
            if box_y < 40 or box_y + box_h > height - 40:
                dy = -dy
                
            # Trigger recognition simulation every 150 frames
            if frame_count > 0 and frame_count % 150 == 0:
                gallery = database.load_gallery()
                if gallery:
                    import random
                    entry = random.choice(gallery)
                    matched_student = entry
                    if random.random() < 0.8:
                        matched_score = random.uniform(config.CONFIDENT_MATCH_THRESHOLD, 0.98)
                        matched_status = "confident"
                    else:
                        matched_score = random.uniform(config.AMBIGUOUS_MATCH_THRESHOLD, config.CONFIDENT_MATCH_THRESHOLD - 0.01)
                        matched_status = "ambiguous"
                else:
                    matched_student = {"student_id": 999, "name": "Demo Student"}
                    matched_score = 0.88
                    matched_status = "confident"
                
                state = "matched"
                match_timer = 60
                
                student_id = matched_student["student_id"]
                student_name = matched_student["name"]
                
                cooldown_ok = not database.already_marked_recently(
                    student_id, config.DUPLICATE_MARK_COOLDOWN_SECONDS
                )
                if cooldown_ok:
                    if student_id == 999:
                        demo = database.get_student_by_roll("DEMO01")
                        if not demo:
                            demo_id = database.add_student("DEMO01", "Demo Student")
                            database.add_embedding(demo_id, np.random.randn(256), "demo.jpg")
                            student_id = demo_id
                        else:
                            student_id = demo["id"]
                    
                    database.mark_attendance(
                        student_id, student_name, matched_status,
                        matched_score, 0.0012,
                    )
                    pipeline.recent_events.insert(0, {
                        "name": student_name,
                        "status": matched_status,
                        "score": round(matched_score, 3),
                        "time": time.strftime("%H:%M:%S"),
                    })
                    pipeline.recent_events = pipeline.recent_events[:25]
        else:
            match_timer -= 1
            if match_timer <= 0:
                state = "scanning"
                
        # 3. Draw Stylized Face Graphic in Bounding Box
        bx, by, bw, bh = box_x, box_y, box_w, box_h
        face_center_x = bx + bw // 2
        face_center_y = by + bh // 2
        
        # Face skin oval
        cv2.ellipse(frame, (face_center_x, face_center_y), (bw // 3, bh // 2), 0, 0, 360, (200, 180, 150), -1)
        cv2.ellipse(frame, (face_center_x, face_center_y), (bw // 3, bh // 2), 0, 0, 360, (150, 120, 100), 2)
        
        # Eyes
        eye_y = face_center_y - bh // 8
        left_eye_x = face_center_x - bw // 8
        right_eye_x = face_center_x + bw // 8
        
        is_blinking = (frame_count % 60) < 5
        if is_blinking:
            cv2.line(frame, (left_eye_x - 8, eye_y), (left_eye_x + 8, eye_y), (50, 50, 50), 2)
            cv2.line(frame, (right_eye_x - 8, eye_y), (right_eye_x + 8, eye_y), (50, 50, 50), 2)
        else:
            cv2.circle(frame, (left_eye_x, eye_y), 6, (255, 255, 255), -1)
            cv2.circle(frame, (left_eye_x, eye_y), 2, (0, 0, 0), -1)
            cv2.circle(frame, (right_eye_x, eye_y), 6, (255, 255, 255), -1)
            cv2.circle(frame, (right_eye_x, eye_y), 2, (0, 0, 0), -1)
            
        # Nose
        cv2.line(frame, (face_center_x, eye_y + 4), (face_center_x, face_center_y + bh // 10), (120, 90, 70), 2)
        cv2.line(frame, (face_center_x, face_center_y + bh // 10), (face_center_x + 4, face_center_y + bh // 10), (120, 90, 70), 2)
        
        # Smile
        cv2.ellipse(frame, (face_center_x, face_center_y + bh // 5), (bw // 8, bh // 12), 0, 0, 180, (80, 50, 200), 2)
        
        # 4. Draw HUD Box & Label overlays
        if state == "scanning":
            color = (150, 150, 150)
            label = "Scanning..."
            cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), color, 2)
            cv2.putText(frame, label, (bx, by - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            # Tech target corners
            lac = 15
            cv2.line(frame, (bx, by), (bx + lac, by), (255, 255, 255), 2)
            cv2.line(frame, (bx, by), (bx, by + lac), (255, 255, 255), 2)
            cv2.line(frame, (bx + bw, by), (bx + bw - lac, by), (255, 255, 255), 2)
            cv2.line(frame, (bx + bw, by), (bx + bw, by + lac), (255, 255, 255), 2)
            cv2.line(frame, (bx, by + bh), (bx + lac, by + bh), (255, 255, 255), 2)
            cv2.line(frame, (bx, by + bh), (bx, by + bh - lac), (255, 255, 255), 2)
            cv2.line(frame, (bx + bw, by + bh), (bx + bw - lac, by + bh), (255, 255, 255), 2)
            cv2.line(frame, (bx + bw, by + bh), (bx + bw, by + bh - lac), (255, 255, 255), 2)
        else:
            color = STATUS_COLORS[matched_status]
            label = f"{matched_student['name']} ({matched_score:.2f})"
            if matched_status == "ambiguous":
                label += " - review"
            cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), color, 2)
            cv2.putText(frame, label, (bx, by - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            cv2.drawMarker(frame, (face_center_x, face_center_y), color, cv2.MARKER_CROSS, 20, 2)
            
        # Headers/Footers
        cv2.putText(frame, "MOCK CAMERA STREAM - ACTIVE", (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
        cv2.putText(frame, "Webcam offline. Showing simulated face recognition.", (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
        cv2.putText(frame, "Add images in data/known_faces/ and run 'python enroll.py --all'", (15, height - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), config.JPEG_QUALITY])
        if ok:
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
        
        time.sleep(0.033)
        frame_count += 1


def raw_camera_generator(camera_index: int = None):
    """Generator for raw camera feed without face detection overlays"""
    if getattr(config, "MOCK_CAMERA_MODE", False):
        print("[*] Mock camera mode is enabled in config. Skipping physical webcam access.")
        yield from mjpeg_mock_generator(AttendancePipeline())
        return

    cam_index = camera_index if camera_index is not None else config.CAMERA_INDEX
    print(f"[*] Initializing raw camera feed index {cam_index}...")
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        print(f"[!] Warning: Camera index {cam_index} could not be opened.")
        print("[*] Falling back to high-fidelity mock streaming mode.")
        yield from mjpeg_mock_generator(AttendancePipeline())
        return

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[!] Error reading frame from camera. Switching to mock mode.")
                yield from mjpeg_mock_generator(AttendancePipeline())
                break
            ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), config.JPEG_QUALITY])
            if not ok:
                continue
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
    finally:
        cap.release()


def mjpeg_generator(pipeline: AttendancePipeline, camera_index: int = None):
    # If mock camera mode is forced, skip physical camera access entirely
    if getattr(config, "MOCK_CAMERA_MODE", False):
        print("[*] Mock camera mode is enabled in config. Skipping physical webcam access.")
        yield from mjpeg_mock_generator(pipeline)
        return

    cam_index = camera_index if camera_index is not None else config.CAMERA_INDEX
    print(f"[*] Initializing camera index {cam_index}...")
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        print(f"[!] Warning: Camera index {cam_index} could not be opened.")
        print("[*] Falling back to high-fidelity mock streaming mode.")
        yield from mjpeg_mock_generator(pipeline)
        return

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[!] Error reading frame from camera. Switching to mock mode.")
                yield from mjpeg_mock_generator(pipeline)
                break
            frame = pipeline.process_frame(frame)
            ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), config.JPEG_QUALITY])
            if not ok:
                continue
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
    finally:
        cap.release()
