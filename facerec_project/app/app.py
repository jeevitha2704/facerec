"""
Flask web application: 4-page attendance system.
Pages: Dashboard, Enroll, Students, Attendance
"""
import os
import sys
import base64
import datetime
import numpy as np
import cv2

from flask import Flask, render_template, Response, jsonify, send_file, request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import config
from app.utils import database
from app.utils.report import generate_daily_report
from app.utils.face_detector import FaceDetector
from app.utils.feature_extractor import extract_fused_features
from app.pipeline import AttendancePipeline, mjpeg_generator, raw_camera_generator

app = Flask(__name__)
database.init_db()
pipeline = AttendancePipeline()


# ─────────────────────────────────────────────
# PAGE ROUTES
# ─────────────────────────────────────────────

@app.route("/")
def dashboard():
    students = database.list_students()
    todays = database.get_todays_attendance()
    present_ids = {r["student_id"] for r in todays}
    absent_count = max(0, len(students) - len(present_ids))
    return render_template(
        "dashboard.html",
        total_students=len(students),
        present_count=len(present_ids),
        absent_count=absent_count,
        thresholds={
            "confident": config.CONFIDENT_MATCH_THRESHOLD,
            "ambiguous": config.AMBIGUOUS_MATCH_THRESHOLD,
        },
    )


@app.route("/enroll")
def enroll_page():
    return render_template("enroll.html")


@app.route("/students")
def students_page():
    students = database.list_students()
    # Count embeddings per student
    with database.db_cursor() as conn:
        counts = {
            row[0]: row[1]
            for row in conn.execute(
                "SELECT student_id, COUNT(*) FROM embeddings GROUP BY student_id"
            ).fetchall()
        }
    for s in students:
        s["embedding_count"] = counts.get(s["id"], 0)
    return render_template("students.html", students=students)


@app.route("/attendance")
def attendance_page():
    students = database.list_students()
    todays = database.get_todays_attendance()
    present_ids = {r["student_id"] for r in todays}
    absent_count = max(0, len(students) - len(present_ids))
    today_str = datetime.date.today().isoformat()
    return render_template(
        "attendance.html",
        total_students=len(students),
        present_count=len(present_ids),
        absent_count=absent_count,
        today=today_str,
    )


# ─────────────────────────────────────────────
# VIDEO STREAM
# ─────────────────────────────────────────────

@app.route("/video_feed")
def video_feed():
    return Response(
        mjpeg_generator(pipeline),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/raw_camera_feed")
def raw_camera_feed():
    """Raw camera feed without face detection overlays - for enrollment page"""
    return Response(
        raw_camera_generator(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


# ─────────────────────────────────────────────
# API ROUTES
# ─────────────────────────────────────────────

@app.route("/api/recent_events")
def recent_events():
    return jsonify(pipeline.recent_events)


@app.route("/api/attendance_today")
def attendance_today():
    return jsonify(database.get_todays_attendance())


@app.route("/api/attendance_by_date")
def attendance_by_date():
    date_str = request.args.get("date", datetime.date.today().isoformat())
    try:
        day = datetime.date.fromisoformat(date_str)
    except ValueError:
        return jsonify({"error": "Invalid date format. Use YYYY-MM-DD."}), 400

    start = datetime.datetime.combine(day, datetime.time.min).timestamp()
    end = datetime.datetime.combine(day, datetime.time.max).timestamp()

    with database.db_cursor() as conn:
        rows = conn.execute(
            "SELECT a.*, s.roll_no FROM attendance a "
            "LEFT JOIN students s ON a.student_id = s.id "
            "WHERE a.marked_at >= ? AND a.marked_at <= ? ORDER BY a.marked_at DESC",
            (start, end),
        ).fetchall()
    records = [dict(r) for r in rows]

    all_students = database.list_students()
    present_ids = {r["student_id"] for r in records}

    # Deduplicate — keep best score per student
    best = {}
    for r in records:
        sid = r["student_id"]
        if sid not in best or r["score"] > best[sid]["score"]:
            best[sid] = r

    present = list(best.values())
    absent = [s for s in all_students if s["id"] not in present_ids]

    return jsonify({
        "date": date_str,
        "present": present,
        "absent": absent,
        "present_count": len(present),
        "absent_count": len(absent),
        "total": len(all_students),
    })


@app.route("/api/students")
def api_students():
    return jsonify(database.list_students())


@app.route("/api/register_student", methods=["POST"])
def register_student():
    """Register a student from uploaded photos"""
    name = request.form.get("name", "").strip()
    roll_no = request.form.get("roll_no", "").strip()
    photos = request.files.getlist("photos")

    if not name or not roll_no:
        return jsonify({"success": False, "message": "Name and Roll Number are required."}), 400
    if not photos or len(photos) == 0:
        return jsonify({"success": False, "message": "No photos uploaded."}), 400

    # Get or create student
    student = database.get_student_by_roll(roll_no)
    if student is None:
        student_id = database.add_student(roll_no, name)
        created_new = True
    else:
        student_id = student["id"]
        created_new = False

    # Process each photo
    detector = FaceDetector()
    successful_enrollments = 0
    
    # Create folder for saving photos
    folder_name = f"{roll_no}_{name.replace(' ', '_')}"
    student_dir = os.path.join(config.KNOWN_FACES_DIR, folder_name)
    os.makedirs(student_dir, exist_ok=True)

    import time as _time
    for i, photo in enumerate(photos):
        if photo.filename == '':
            continue
            
        # Read image
        file_bytes = photo.read()
        nparr = np.frombuffer(file_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None:
            continue
            
        # Save image
        filename = f"upload_{int(_time.time())}_{i}.jpg"
        filepath = os.path.join(student_dir, filename)
        cv2.imwrite(filepath, frame)
        
        # Detect face
        faces = detector.detect_faces(frame)
        if len(faces) == 0:
            try:
                os.remove(filepath)
            except:
                pass
            continue
            
        if len(faces) > 1:
            faces = [max(faces, key=lambda b: b[2] * b[3])]

        face_crop = detector.crop_and_normalize(frame, faces[0])
        if face_crop is None:
            continue

        vector = extract_fused_features(face_crop)
        database.add_embedding(student_id, vector, source_image=filename)
        successful_enrollments += 1

    if successful_enrollments == 0:
        return jsonify({
            "success": False,
            "message": "No valid faces detected in any of the uploaded photos. Please ensure faces are clearly visible."
        }), 400

    action = "registered" if created_new else "updated"
    return jsonify({
        "success": True,
        "message": f"Successfully {action} {name} ({roll_no})! {successful_enrollments} face(s) enrolled."
    })


@app.route("/api/delete_student/<int:student_id>", methods=["DELETE"])
def delete_student(student_id):
    with database.db_cursor() as conn:
        student = conn.execute(
            "SELECT * FROM students WHERE id = ?", (student_id,)
        ).fetchone()
        if not student:
            return jsonify({"success": False, "message": "Student not found."}), 404
        name = student["name"]
        conn.execute("DELETE FROM embeddings WHERE student_id = ?", (student_id,))
        conn.execute("DELETE FROM attendance WHERE student_id = ?", (student_id,))
        conn.execute("DELETE FROM students WHERE id = ?", (student_id,))
    return jsonify({"success": True, "message": f"Student {name} deleted successfully."})


@app.route("/api/capture_from_camera", methods=["POST"])
def capture_from_camera():
    """Captures a frame from the live camera feed and returns it as base64"""
    if pipeline.last_raw_frame is None:
        return jsonify({"success": False, "message": "Camera not ready. Please wait a moment."}), 400
    
    try:
        frame = pipeline.last_raw_frame.copy()
        ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), config.JPEG_QUALITY])
        if not ok:
            return jsonify({"success": False, "message": "Failed to encode captured frame."}), 500
        
        image_data = base64.b64encode(buffer.tobytes()).decode('utf-8')
        return jsonify({
            "success": True,
            "image_data": image_data,
            "message": "Face captured successfully!"
        })
    except Exception as e:
        return jsonify({"success": False, "message": f"Error capturing frame: {e}"}), 500


@app.route("/api/capture_enroll", methods=["POST"])
def capture_enroll():
    """Accepts a base64 JPEG from the browser webcam, detects face, saves embedding."""
    name = request.form.get("name", "").strip()
    roll_no = request.form.get("roll_no", "").strip()
    image_data = request.form.get("image_data", "")

    if not name or not roll_no:
        return jsonify({"success": False, "message": "Name and Roll Number are required."}), 400
    if not image_data:
        return jsonify({"success": False, "message": "No image data received."}), 400

    # Decode base64 image
    try:
        if "," in image_data:
            image_data = image_data.split(",", 1)[1]
        img_bytes = base64.b64decode(image_data)
        nparr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Could not decode image")
    except Exception as e:
        return jsonify({"success": False, "message": f"Invalid image data: {e}"}), 400

    # Save image to known_faces folder
    folder_name = f"{roll_no}_{name.replace(' ', '_')}"
    student_dir = os.path.join(config.KNOWN_FACES_DIR, folder_name)
    os.makedirs(student_dir, exist_ok=True)

    import time as _time
    filename = f"capture_{int(_time.time())}.jpg"
    filepath = os.path.join(student_dir, filename)
    cv2.imwrite(filepath, frame)

    # Detect face
    detector = FaceDetector()
    faces = detector.detect_faces(frame)
    if len(faces) == 0:
        try:
            os.remove(filepath)
        except:
            pass
        return jsonify({
            "success": False,
            "message": "No face detected in the captured image. Please ensure your face is clearly visible and well-lit."
        }), 400

    if len(faces) > 1:
        faces = [max(faces, key=lambda b: b[2] * b[3])]

    face_crop = detector.crop_and_normalize(frame, faces[0])
    if face_crop is None:
        return jsonify({"success": False, "message": "Failed to crop face from image."}), 400

    vector = extract_fused_features(face_crop)

    # Get or create student
    student = database.get_student_by_roll(roll_no)
    if student is None:
        student_id = database.add_student(roll_no, name)
        created_new = True
    else:
        student_id = student["id"]
        created_new = False

    database.add_embedding(student_id, vector, source_image=filename)

    action = "registered" if created_new else "updated"
    return jsonify({
        "success": True,
        "message": f"Successfully {action} {name} ({roll_no})! Face enrolled from live capture."
    })


@app.route("/report/download")
def download_report():
    filepath = generate_daily_report()
    return send_file(filepath, as_attachment=True)


@app.route("/report/download")
def download_report():
    filepath = generate_daily_report()
    return send_file(filepath, as_attachment=True)


@app.route("/report/download_by_date")
def download_report_by_date():
    date_str = request.args.get("date", datetime.date.today().isoformat())
    filepath = generate_daily_report(date_str=date_str)
    return send_file(filepath, as_attachment=True)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True, threaded=True)
