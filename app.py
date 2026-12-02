"""Flask dashboard for the contactless smart attendance system.

Run with:  python app.py     (then open http://127.0.0.1:5000)
Default login: faculty / faculty123
"""
from __future__ import annotations

import datetime as dt
import shutil
from typing import Optional

import config  # sets TF env vars; import first
from flask import (
    Flask,
    Response,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    url_for,
)
from flask_login import (
    LoginManager,
    UserMixin,
    current_user,
    login_required,
    login_user,
    logout_user,
)
from werkzeug.security import check_password_hash
from werkzeug.utils import secure_filename

from attendance import reports
from attendance.db import (
    Embedding,
    FacultyUser,
    Student,
    Subject,
    get_session,
    init_db,
)
from attendance.enrolment import get_or_create_student, student_dir

app = Flask(__name__, template_folder="web/templates", static_folder="web/static")
app.config["SECRET_KEY"] = config.SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024  # generous, for image batches

login_manager = LoginManager(app)
login_manager.login_view = "login"


class LoginUser(UserMixin):
    def __init__(self, row: FacultyUser) -> None:
        self.id = str(row.id)
        self.username = row.username
        self.display_name = row.display_name


@login_manager.user_loader
def load_user(user_id: str):
    with get_session() as s:
        row = s.get(FacultyUser, int(user_id))
        return LoginUser(row) if row else None


def _parse_date(value: str) -> Optional[dt.date]:
    try:
        return dt.date.fromisoformat(value) if value else None
    except ValueError:
        return None


def _csv_response(csv_text: str, filename: str) -> Response:
    return Response(
        csv_text,
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


# --- auth -----------------------------------------------------------------
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        with get_session() as s:
            row = s.query(FacultyUser).filter_by(username=username).one_or_none()
        if row and check_password_hash(row.password_hash, password):
            login_user(LoginUser(row))
            return redirect(request.args.get("next") or url_for("dashboard"))
        flash("Invalid username or password", "error")
    return render_template("login.html")


@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for("login"))


# --- dashboard ------------------------------------------------------------
@app.route("/")
@login_required
def dashboard():
    return render_template(
        "dashboard.html",
        stats=reports.dashboard_stats(),
        sessions=reports.list_sessions(limit=8),
        subjects=reports.list_subjects(),
        trend=reports.attendance_trend(),
        threshold=config.DEFAULTER_THRESHOLD,
    )


# --- students and enrolment ----------------------------------------------
@app.route("/students")
@login_required
def students():
    from attendance.embeddings import EnrolledGallery

    return render_template(
        "students.html",
        students=reports.list_students(),
        look_alikes=EnrolledGallery.load().look_alikes(),
    )


@app.route("/students/add", methods=["POST"])
@login_required
def add_student():
    roll_no = request.form.get("roll_no", "").strip()
    name = request.form.get("name", "").strip()
    email = request.form.get("email", "").strip() or None
    consent = request.form.get("consent") == "on"
    if not roll_no or not name:
        flash("Roll number and name are required", "error")
        return redirect(url_for("students"))
    if not consent:
        flash("Written consent must be recorded before enrolling a face", "error")
        return redirect(url_for("students"))
    student_id = get_or_create_student(roll_no, name, email, consent)
    if request.form.get("capture_now") == "on":
        # Straight to the webcam: the enrolment page starts the camera itself.
        return redirect(url_for("enrol_capture", student_id=student_id))
    flash(f"{roll_no} added. Use 'Capture' to enrol their face.", "ok")
    return redirect(url_for("students"))


# --- webcam enrolment from the dashboard ----------------------------------
@app.route("/students/<int:student_id>/capture")
@login_required
def enrol_capture(student_id: int):
    from attendance.enrol_live import EnrolmentWorker

    with get_session() as s:
        student = s.get(Student, student_id)
        if student is None:
            abort(404)
        roll, name = student.roll_no, student.name
    camera_index = int(request.args.get("camera") or 0)
    error = None
    try:
        EnrolmentWorker.instance().start(student_id, roll, name, camera_index)
    except Exception as exc:
        error = str(exc)
    return render_template(
        "enrol.html",
        student_id=student_id,
        roll_no=roll,
        name=name,
        start_error=error,
        target=config.ENROL_TARGET_IMAGES,
    )


@app.route("/enrol/stream")
@login_required
def enrol_stream():
    from attendance.enrol_live import EnrolmentWorker

    return Response(
        EnrolmentWorker.instance().frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/enrol/state")
@login_required
def enrol_state():
    from attendance.enrol_live import EnrolmentWorker

    return jsonify(EnrolmentWorker.instance().snapshot())


@app.route("/enrol/cancel", methods=["POST"])
@login_required
def enrol_cancel():
    from attendance.enrol_live import EnrolmentWorker

    EnrolmentWorker.instance().cancel()
    return jsonify(ok=True)


@app.route("/students/<int:student_id>/delete", methods=["POST"])
@login_required
def delete_student(student_id: int):
    with get_session() as s:
        student = s.get(Student, student_id)
        if student is None:
            abort(404)
        roll = student.roll_no
        s.delete(student)
        s.commit()
    shutil.rmtree(student_dir(roll), ignore_errors=True)
    flash(f"{roll} and their face data were deleted", "ok")
    return redirect(url_for("students"))


@app.route("/students/<int:student_id>/upload", methods=["POST"])
@login_required
def upload_images(student_id: int):
    """Enrol from uploaded photographs instead of the webcam."""
    import shutil

    from attendance.enrolment import (
        FaceConflictError, check_face, embed_directory, embed_paths, store_embedding,
    )

    with get_session() as s:
        student = s.get(Student, student_id)
        if student is None:
            abort(404)
        roll = student.roll_no
        has_face = student.embedding is not None

    files = [f for f in request.files.getlist("images") if f and f.filename]
    if not files:
        flash("No images selected", "error")
        return redirect(url_for("students"))

    # New photos wait in a staging folder until they pass the identity check,
    # so a refused upload never mixes someone else's face into this student's.
    target = student_dir(roll)
    staging = target / "_uploading"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    try:
        existing = len(list(target.glob("*.jpg")))
        for i, file in enumerate(files, start=existing + 1):
            name = secure_filename(file.filename) or f"{i}.jpg"
            file.save(staging / f"{i:03d}_{name.rsplit('.', 1)[0]}.jpg")

        new_vectors = embed_paths(sorted(staging.glob("*.jpg")))
        if not new_vectors:
            flash("None of the uploaded images had exactly one clearly detectable face", "error")
            return redirect(url_for("students"))
        try:
            # Every photo must be this student, not another enrolled student.
            for v in new_vectors:
                check_face(v, student_id if has_face else None, roll)
        except FaceConflictError as exc:
            flash(str(exc), "error")
            return redirect(url_for("students"))

        for photo in staging.glob("*.jpg"):
            photo.replace(target / photo.name)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    vector, used = embed_directory(roll)
    if vector is None:
        flash("None of the uploaded images had exactly one clearly detectable face", "error")
        return redirect(url_for("students"))
    store_embedding(student_id, vector, used)
    if used < config.ENROL_MIN_IMAGES:
        flash(
            f"Embedding stored from only {used} usable images; "
            f"{config.ENROL_MIN_IMAGES}+ is recommended for reliable recognition",
            "warn",
        )
    else:
        flash(f"Embedding stored for {roll} from {used} images", "ok")
    return redirect(url_for("students"))


@app.route("/students/<int:student_id>/reset-face", methods=["POST"])
@login_required
def reset_face(student_id: int):
    """Delete a student's stored face so it can be enrolled again from scratch."""
    from attendance.enrolment import clear_face

    try:
        roll = clear_face(student_id)
    except ValueError:
        abort(404)
    flash(f"Face for {roll} removed. Capture it again to re-enrol.", "ok")
    return redirect(url_for("students"))


# --- subjects -------------------------------------------------------------
@app.route("/subjects", methods=["GET", "POST"])
@login_required
def subjects():
    if request.method == "POST":
        code = request.form.get("code", "").strip().upper()
        name = request.form.get("name", "").strip()
        class_name = request.form.get("class_name", "").strip()[:80] or None
        planned = int(request.form.get("planned") or 40)
        if not code or not name:
            flash("Subject code and name are required", "error")
        else:
            with get_session() as s:
                if s.query(Subject).filter_by(code=code).count():
                    flash(f"Subject {code} already exists", "error")
                else:
                    sub = Subject(code=code, name=name, class_name=class_name,
                                  total_sessions_planned=planned)
                    s.add(sub)
                    s.commit()
                    flash(f"Subject {code} added. Now upload its class list.", "ok")
                    return redirect(url_for("subject_detail", subject_id=sub.id))
        return redirect(url_for("subjects"))
    return render_template("subjects.html", subjects=reports.list_subjects())


# --- subject class lists ----------------------------------------------------
@app.route("/subjects/<int:subject_id>")
@login_required
def subject_detail(subject_id: int):
    from attendance import roster

    with get_session() as s:
        sub = s.get(Subject, subject_id)
        if sub is None:
            abort(404)
        info = {"id": sub.id, "code": sub.code, "name": sub.name,
                "class_name": sub.class_name or "", "planned": sub.total_sessions_planned}
    members = roster.members(subject_id)
    member_ids = {m["id"] for m in members}
    others = [st for st in reports.list_students() if st["id"] not in member_ids]
    return render_template("subject_detail.html", sub=info, members=members, others=others)


@app.route("/subjects/<int:subject_id>/edit", methods=["POST"])
@login_required
def subject_edit(subject_id: int):
    with get_session() as s:
        sub = s.get(Subject, subject_id)
        if sub is None:
            abort(404)
        sub.name = request.form.get("name", "").strip() or sub.name
        sub.class_name = request.form.get("class_name", "").strip()[:80] or None
        sub.total_sessions_planned = int(request.form.get("planned") or sub.total_sessions_planned)
        s.commit()
    flash("Subject details saved", "ok")
    return redirect(url_for("subject_detail", subject_id=subject_id))


@app.route("/subjects/<int:subject_id>/roster/upload", methods=["POST"])
@login_required
def roster_upload(subject_id: int):
    from attendance import roster

    f = request.files.get("roster")
    if not f or not f.filename:
        flash("Choose a class list file to upload", "error")
        return redirect(url_for("subject_detail", subject_id=subject_id))
    try:
        rows = roster.parse_rows(roster.read_table(f.filename, f.read()))
        st = roster.import_roster(subject_id, rows, replace=request.form.get("replace") == "on")
    except roster.RosterError as exc:
        flash(str(exc), "error")
        return redirect(url_for("subject_detail", subject_id=subject_id))
    parts = [f"{st['added']} added"]
    if st["already"]:
        parts.append(f"{st['already']} already on the list")
    if st["removed"]:
        parts.append(f"{st['removed']} removed")
    if st["created"]:
        parts.append(f"{st['created']} new students registered (capture their faces on the Students page)")
    flash(f"Class list uploaded from {f.filename}: " + ", ".join(parts) + f". {st['total']} students in this subject now.", "ok")
    return redirect(url_for("subject_detail", subject_id=subject_id))


@app.route("/subjects/<int:subject_id>/roster/add", methods=["POST"])
@login_required
def roster_add(subject_id: int):
    from attendance import roster

    try:
        flash(roster.add_one(subject_id, request.form.get("roll_no", "")), "ok")
    except roster.RosterError as exc:
        flash(str(exc), "error")
    return redirect(url_for("subject_detail", subject_id=subject_id))


@app.route("/subjects/<int:subject_id>/roster/<int:student_id>/remove", methods=["POST"])
@login_required
def roster_remove(subject_id: int, student_id: int):
    from attendance import roster

    roster.remove(subject_id, student_id)
    flash("Removed from this subject's class list (their attendance history is kept)", "ok")
    return redirect(url_for("subject_detail", subject_id=subject_id))


@app.route("/subjects/<int:subject_id>/roster/clear", methods=["POST"])
@login_required
def roster_clear(subject_id: int):
    from attendance import roster

    n = roster.clear(subject_id)
    flash(f"Class list cleared ({n} removed). Every student now counts for this subject.", "ok")
    return redirect(url_for("subject_detail", subject_id=subject_id))


@app.route("/subjects/class-list-template.csv")
@login_required
def roster_template():
    from attendance.roster import TEMPLATE_CSV

    return _csv_response(TEMPLATE_CSV, "class_list_template.csv")


# --- live session ---------------------------------------------------------
@app.route("/live")
@login_required
def live():
    from attendance.live import LiveSessionWorker

    worker = LiveSessionWorker.instance()
    return render_template(
        "live.html",
        subjects=reports.list_subjects(),
        state=worker.snapshot(),
        match_threshold=config.MATCH_THRESHOLD,
        ear_threshold=config.EAR_THRESHOLD,
        window=config.LIVENESS_WINDOW_SECONDS,
    )


@app.route("/live/start", methods=["POST"])
@login_required
def live_start():
    from attendance.live import LiveSessionWorker

    subject_code = request.form.get("subject_code", "").strip()
    camera_index = int(request.form.get("camera_index") or 0)
    from attendance.enrol_live import EnrolmentWorker

    if EnrolmentWorker.instance().running:
        flash("A student is being enrolled and the camera is busy. Finish that first.", "error")
        return redirect(url_for("live"))
    try:
        LiveSessionWorker.instance().start(
            subject_code, current_user.display_name, camera_index
        )
        flash(f"Session starting for {subject_code}", "ok")
    except Exception as exc:
        flash(str(exc), "error")
    return redirect(url_for("live"))


@app.route("/live/stop", methods=["POST"])
@login_required
def live_stop():
    from attendance.live import LiveSessionWorker

    if LiveSessionWorker.instance().stop():
        flash("Session closed", "ok")
    else:
        flash(
            "The session is still finishing the frame it was on. The camera will "
            "be released in a moment; refresh before starting a new session.",
            "warn",
        )
    return redirect(url_for("live"))


@app.route("/live/stream")
@login_required
def live_stream():
    from attendance.live import LiveSessionWorker

    return Response(
        LiveSessionWorker.instance().frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/live/state")
@login_required
def live_state():
    from attendance.live import LiveSessionWorker

    return jsonify(LiveSessionWorker.instance().snapshot())


# --- reports --------------------------------------------------------------
@app.route("/sessions")
@login_required
def sessions_view():
    subject = request.args.get("subject") or None
    return render_template(
        "sessions.html",
        sessions=reports.list_sessions(subject),
        subjects=reports.list_subjects(),
        selected=subject,
    )


@app.route("/sessions/<int:session_id>")
@login_required
def session_view(session_id: int):
    detail = reports.session_detail(session_id)
    if not detail:
        abort(404)
    return render_template("session_detail.html", **detail)


@app.route("/sessions/<int:session_id>.csv")
@login_required
def session_csv(session_id: int):
    detail = reports.session_detail(session_id)
    if not detail:
        abort(404)
    return _csv_response(
        reports.to_csv(detail["rows"]),
        f"session_{session_id}_{detail['session']['date']}.csv",
    )


@app.route("/reports")
@login_required
def reports_view():
    subject = request.args.get("subject") or None
    rows = reports.subject_percentages(
        subject,
        _parse_date(request.args.get("from", "")),
        _parse_date(request.args.get("to", "")),
    )
    return render_template(
        "reports.html",
        rows=rows,
        subjects=reports.list_subjects(),
        selected=subject,
        date_from=request.args.get("from", ""),
        date_to=request.args.get("to", ""),
        threshold=config.DEFAULTER_THRESHOLD,
    )


@app.route("/records")
@login_required
def records_view():
    from attendance.records import EXCEL_PATH, register_rows

    subject = request.args.get("subject") or None
    status = request.args.get("status") or None
    search = request.args.get("q", "")
    date_from = _parse_date(request.args.get("from", ""))
    date_to = _parse_date(request.args.get("to", ""))
    rows = register_rows(subject, date_from, date_to, status, search)
    counts = {k: sum(1 for r in rows if r["status"] == k) for k in ("present", "late", "absent")}
    return render_template(
        "records.html",
        rows=rows[:2000],
        total=len(rows),
        counts=counts,
        subjects=reports.list_subjects(),
        selected=subject,
        status=status or "",
        q=search,
        date_from=request.args.get("from", ""),
        date_to=request.args.get("to", ""),
        excel_path=str(EXCEL_PATH),
    )


@app.route("/records/attendance.xlsx")
@login_required
def records_xlsx():
    from attendance.records import build_workbook, save_excel_file

    subject = request.args.get("subject") or None
    date_from = _parse_date(request.args.get("from", ""))
    date_to = _parse_date(request.args.get("to", ""))
    if not (subject or date_from or date_to):
        save_excel_file()  # keep the copy in the project folder current too
    data = build_workbook(subject, date_from, date_to)
    name = f"attendance_{subject or 'all'}_{dt.date.today().isoformat()}.xlsx"
    return Response(
        data,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f"attachment; filename={name}"},
    )


@app.route("/reports/attendance.csv")
@login_required
def reports_csv():
    subject = request.args.get("subject") or None
    rows = reports.subject_percentages(
        subject,
        _parse_date(request.args.get("from", "")),
        _parse_date(request.args.get("to", "")),
    )
    return _csv_response(reports.to_csv(rows), f"attendance_{subject or 'all'}.csv")


@app.route("/reports/defaulters.csv")
@login_required
def defaulters_csv():
    subject = request.args.get("subject") or None
    threshold = float(request.args.get("threshold") or config.DEFAULTER_THRESHOLD)
    rows = reports.defaulters(subject, threshold)
    return _csv_response(
        reports.to_csv(rows), f"defaulters_{subject or 'all'}_below_{threshold:g}.csv"
    )


@app.errorhandler(404)
def not_found(_):
    return render_template("404.html"), 404


if __name__ == "__main__":
    init_db()
    from attendance.records import save_excel_file

    save_excel_file()  # make sure attendance_records.xlsx exists from the start
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
