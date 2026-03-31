import cv2
import numpy as np
import mediapipe as mp
import pygame
from tensorflow.keras.models import load_model
import os
from datetime import datetime

# -------------------------------
# INITIAL SETUP
# -------------------------------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
model_path = os.path.join(BASE_DIR, "drowsiness_model.h5")

model = load_model(model_path)

pygame.mixer.init()
alarm_path = os.path.join(BASE_DIR, "static", "alarm.mp3")
pygame.mixer.music.load(alarm_path)

alarm_active = False

# EAR detection stabilization
frame_counter = 0
DROWSY_FRAMES = 15
EAR_THRESHOLD = 0.22

mp_face_mesh = mp.solutions.face_mesh.FaceMesh(refine_landmarks=True)

# -------------------------------
# HELPER FUNCTIONS
# -------------------------------
def eye_aspect_ratio(eye):
    A = np.linalg.norm(eye[1] - eye[5])
    B = np.linalg.norm(eye[2] - eye[4])
    C = np.linalg.norm(eye[0] - eye[3])
    return (A + B) / (2.0 * C)


def stop_alarm_sound():
    global alarm_active
    alarm_active = False
    pygame.mixer.music.stop()


def cnn_predict(frame):
    img = cv2.resize(frame, (224, 224))
    img = img / 255.0
    img = np.reshape(img, (1, 224, 224, 3))

    pred = model.predict(img, verbose=0)

    label = int(np.argmax(pred))
    confidence = float(np.max(pred))

    return label, confidence


# -------------------------------
# LOGGING FUNCTIONS
# -------------------------------
def log_drowsiness_event():
    now = datetime.now()
    with open("drowsiness_log.txt", "a") as f:
        f.write(f"{now.date()},{now.time().strftime('%H:%M:%S')},Drowsy,Alarm ON\n")


def log_awake_event():
    now = datetime.now()
    with open("drowsiness_log.txt", "a") as f:
        f.write(f"{now.date()},{now.time().strftime('%H:%M:%S')},Awake,Alarm OFF\n")


# -------------------------------
# MAIN DETECTION FUNCTION
# -------------------------------
def detect_drowsiness(frame):
    global alarm_active
    global frame_counter

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = mp_face_mesh.process(rgb_frame)

    ear = None

    if results.multi_face_landmarks:
        for face in results.multi_face_landmarks:
            h, w, _ = frame.shape
            landmarks = np.array(
                [(int(p.x * w), int(p.y * h)) for p in face.landmark]
            )

            left_eye_idx = [33, 160, 158, 133, 153, 144]
            right_eye_idx = [362, 385, 387, 263, 373, 380]

            left_eye = np.array([landmarks[i] for i in left_eye_idx])
            right_eye = np.array([landmarks[i] for i in right_eye_idx])

            ear = (
                eye_aspect_ratio(left_eye)
                + eye_aspect_ratio(right_eye)
            ) / 2

    # EAR logic
    if ear is not None and ear < EAR_THRESHOLD:
        frame_counter += 1
    else:
        frame_counter = 0

    # CNN prediction
    label, confidence = cnn_predict(frame)

    # ---------------- FINAL DECISION ----------------
    if frame_counter >= DROWSY_FRAMES or label == 1:
        cv2.putText(
            frame,
            "DROWSY DETECTED!",
            (50, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            3,
        )

        if not alarm_active:
            alarm_active = True
            pygame.mixer.music.play(-1)
            log_drowsiness_event()

    else:
        cv2.putText(
            frame,
            "AWAKE",
            (50, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            3,
        )

        log_awake_event()

    # CNN status text
    cv2.putText(
        frame,
        f"CNN: {'DROWSY' if label == 1 else 'AWAKE'}",
        (50, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2,
    )

    return frame
