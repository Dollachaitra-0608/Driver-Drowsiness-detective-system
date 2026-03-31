from flask import Flask, render_template, request, send_file
import cv2
import csv
import pygame
import os
from werkzeug.utils import secure_filename
from detect_drowsiness import (
    cnn_predict,
    stop_alarm_sound,
    log_drowsiness_event,
)
from reportlab.pdfgen import canvas

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static"),
)

pygame.mixer.init()
pygame.mixer.music.load(os.path.join(BASE_DIR, "static", "alarm.mp3"))

uploaded_image_path = None


# ---------------- LANDING PAGE ----------------
@app.route("/")
def landing():
    return render_template("landing.html")


# ---------------- HOME PAGE ----------------
@app.route("/home")
def home():
    return render_template("index.html")


# ---------------- IMAGE UPLOAD ----------------
@app.route("/upload", methods=["POST"])
def upload_image():
    global uploaded_image_path

    file = request.files["file"]
    filename = secure_filename(file.filename)

    uploaded_image_path = os.path.join("static", filename)
    file.save(uploaded_image_path)

    return render_template(
        "index.html",
        uploaded_image=uploaded_image_path
    )


# ---------------- START DETECTION ----------------
@app.route("/start_detection", methods=["POST"])
def start_detection():
    file = request.files["file"]
    filename = secure_filename(file.filename)

    upload_path = os.path.join("static", filename)
    file.save(upload_path)

    img = cv2.imread(upload_path)
    label, confidence = cnn_predict(img)

    result = "Drowsy" if label == 1 else "Awake"

    # LOGGING FIX
    from detect_drowsiness import log_drowsiness_event, log_awake_event

    if label == 1:
        pygame.mixer.music.play(-1)
        log_drowsiness_event()
    else:
        stop_alarm_sound()
        log_awake_event()

    return render_template(
        "index.html",
        uploaded_image=upload_path,
        result=result,
        confidence=round(confidence, 2),
    )

# ---------------- STOP ALARM ----------------
@app.route("/stop_alarm")
def stop_alarm():
    stop_alarm_sound()
    return "Alarm Stopped"


# ---------------- HISTORY PAGE ----------------
@app.route("/history")
def history():
    records = []

    if os.path.exists("drowsiness_log.txt"):
        with open("drowsiness_log.txt") as f:
            for line in f.readlines():
                parts = line.strip().split(",")
                if len(parts) == 4:
                    records.append(parts)

    return render_template("history.html", records=records)


# ---------------- PROGRESS PAGE ----------------
from collections import defaultdict

@app.route("/progress")
def progress():
    total = 0
    drowsy = 0
    last_date = "-"

    monthly_counts = defaultdict(int)

    if os.path.exists("drowsiness_log.txt"):
        with open("drowsiness_log.txt") as f:
            lines = f.readlines()
            total = len(lines)

            for line in lines:
                parts = line.strip().split(",")
                if len(parts) >= 3:
                    date = parts[0]
                    status = parts[2]

                    month = date[:7]  # YYYY-MM
                    if status == "Drowsy":
                        drowsy += 1
                        monthly_counts[month] += 1

            if total > 0:
                last_date = lines[-1].split(",")[0]

    safety = int(((total - drowsy) / total) * 100) if total else 100

    months = list(monthly_counts.keys())
    values = list(monthly_counts.values())

    return render_template(
        "progress.html",
        total=total,
        drowsy=drowsy,
        safety=safety,
        last_date=last_date,
        months=months,
        values=values
    )

# ---------------- DOWNLOAD CSV ----------------
@app.route("/download/csv")
def download_csv():
    log_path = os.path.join(BASE_DIR, "drowsiness_log.txt")
    csv_path = os.path.join(BASE_DIR, "drowsiness_log.csv")

    if not os.path.exists(log_path):
        return "No log file found"

    with open(log_path) as f:
        lines = f.readlines()

    with open(csv_path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["Date", "Time", "Status", "Alarm"])

        for line in lines:
            writer.writerow(line.strip().split(","))

    return send_file(csv_path, as_attachment=True)

# ---------------- DOWNLOAD PDF ----------------
@app.route("/download/pdf")
def download_pdf():
    log_path = os.path.join(BASE_DIR, "drowsiness_log.txt")
    pdf_path = os.path.join(BASE_DIR, "drowsiness_log.pdf")

    c = canvas.Canvas(pdf_path)
    y = 800
    c.drawString(50, y, "Drowsiness Detection Report")

    if os.path.exists(log_path):
        with open(log_path) as f:
            for line in f.readlines():
                y -= 20
                c.drawString(50, y, line.strip())

    c.save()
    return send_file(pdf_path, as_attachment=True)

if __name__ == "__main__":
    app.run(debug=True)
