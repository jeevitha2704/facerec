"""
Attendance report generation using openpyxl.

Produces a color-coded .xlsx: present students are highlighted green,
absent students red, and ambiguous/manually-reviewed matches amber —
so a faculty member can scan the sheet visually without reading every cell.
"""
import datetime
import os
from openpyxl import Workbook
from openpyxl.styles import PatternFill, Font, Alignment
from app import config
from app.utils import database

GREEN = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
RED = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
AMBER = PatternFill(start_color="FFEB9C", end_color="FFEB9C", fill_type="solid")
HEADER_FILL = PatternFill(start_color="1B2A6B", end_color="1B2A6B", fill_type="solid")
HEADER_FONT = Font(color="FFFFFF", bold=True)


def generate_daily_report(date_str: str = None) -> str:
    if date_str:
        try:
            day = datetime.date.fromisoformat(date_str)
        except ValueError:
            day = datetime.date.today()
    else:
        day = datetime.date.today()

    students = database.list_students()

    start = datetime.datetime.combine(day, datetime.time.min).timestamp()
    end = datetime.datetime.combine(day, datetime.time.max).timestamp()
    with database.db_cursor() as conn:
        rows = conn.execute(
            "SELECT * FROM attendance WHERE marked_at >= ? AND marked_at <= ? ORDER BY marked_at DESC",
            (start, end),
        ).fetchall()
    todays_attendance = [dict(r) for r in rows]

    present_by_student = {}
    for record in todays_attendance:
        sid = record["student_id"]
        if sid not in present_by_student:
            present_by_student[sid] = record  # keep first (earliest) mark

    wb = Workbook()
    ws = wb.active
    ws.title = "Attendance"

    headers = ["Roll No", "Name", "Status", "Match Type", "Similarity Score", "Marked At"]
    ws.append(headers)
    for col_idx, _ in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center")

    with database.db_cursor() as conn:
        roll_lookup = {r["id"]: r["roll_no"] for r in conn.execute("SELECT id, roll_no FROM students").fetchall()}

    row_idx = 2
    for student in students:
        sid = student["id"]
        record = present_by_student.get(sid)
        if record:
            status = "Present"
            match_type = record["status"].capitalize()
            score = round(record["score"], 3)
            marked_at = datetime.datetime.fromtimestamp(record["marked_at"]).strftime("%H:%M:%S")
            fill = AMBER if record["status"] == "ambiguous" else GREEN
        else:
            status, match_type, score, marked_at = "Absent", "-", "-", "-"
            fill = RED

        ws.append([roll_lookup.get(sid, ""), student["name"], status, match_type, score, marked_at])
        for col_idx in range(1, len(headers) + 1):
            ws.cell(row=row_idx, column=col_idx).fill = fill
        row_idx += 1

    for col_cells in ws.columns:
        max_len = max(len(str(c.value)) for c in col_cells if c.value is not None)
        ws.column_dimensions[col_cells[0].column_letter].width = max(12, max_len + 2)

    filename = f"attendance_{day.isoformat()}.xlsx"
    filepath = os.path.join(config.REPORTS_DIR, filename)
    wb.save(filepath)
    return filepath
