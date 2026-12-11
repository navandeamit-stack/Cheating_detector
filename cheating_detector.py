"""
AI CHEATING DETECTOR  -  Python + OpenCV + MediaPipe
Exam-proctoring style monitor with a beep alarm.

Detects:
  1. NO FACE        - student left the frame / covered the camera
  2. MULTIPLE FACES - someone else is in the frame
  3. HEAD TURNED    - looking left / right (yaw)
  4. HEAD DOWN / UP - looking at a phone or notes (pitch)
  5. EYES AWAY      - eyes looking sideways (iris tracking)

A violation must last > HOLD_SECONDS before the alarm fires,
so a quick glance does not trigger it.

Install:
    pip install opencv-python mediapipe==0.10.11 protobuf==4.25.3 numpy pygame

Keys:  C = recalibrate | R = reset score | Q / ESC = quit
"""
# press Q to escpt the program
# cd ~/Downloads/cheating_detection-main
# .venv/bin/python cheating_detector.py

import csv
import os
import sys
import time
from datetime import datetime
import cv2
import mediapipe as mp
import numpy as np


CAMERA_INDEX = 0
DISPLAY_SCALE = 1.0        
HOLD_SECONDS = 1.5         
BEEP_COOLDOWN = 2.0        
CALIBRATION_FRAMES = 45    

YAW_LIMIT = 0.13           
PITCH_LIMIT = 0.12         
GAZE_LIMIT = 0.16         

SAVE_EVIDENCE = True
EVIDENCE_DIR = "evidence"
LOG_FILE = "cheating_log.csv"

# ------------------------------------------------------------------ COLORS (BGR)
CYAN = (255, 229, 0)
GREEN = (120, 255, 80)
RED = (60, 60, 255)
ORANGE = (0, 165, 255)
WHITE = (240, 240, 240)
DARK = (22, 18, 14)


# ------------------------------------------------------------------ BEEP
class Beeper:
    """Cross-platform beep: pygame tone -> winsound -> terminal bell."""

    def __init__(self):
        self.mode = "bell"
        try:
            import pygame
            pygame.mixer.init(frequency=44100, size=-16, channels=1)
            t = np.linspace(0, 0.35, int(44100 * 0.35), False)
            wave = (np.sin(2 * np.pi * 1000 * t) * 0.6 * 32767).astype(np.int16)
            self.sound = pygame.sndarray.make_sound(wave)
            self.mode = "pygame"
        except Exception:
            if sys.platform.startswith("win"):
                self.mode = "winsound"

    def play(self):
        try:
            if self.mode == "pygame":
                self.sound.play()
            elif self.mode == "winsound":
                import winsound
                winsound.Beep(1000, 350)
            else:
                print("\a", end="", flush=True)
        except Exception:
            print("\a", end="", flush=True)


# ------------------------------------------------------------------ HELPERS
def lm_xy(lm, idx, w, h):
    p = lm[idx]
    return np.array([p.x * w, p.y * h])


def head_and_gaze(lm, w, h):
    """Return (yaw_ratio, pitch_ratio, gaze_ratio) from face-mesh landmarks."""
    nose = lm_xy(lm, 1, w, h)
    left_edge = lm_xy(lm, 234, w, h)
    right_edge = lm_xy(lm, 454, w, h)
    top = lm_xy(lm, 10, w, h)
    chin = lm_xy(lm, 152, w, h)

    yaw = (nose[0] - left_edge[0]) / max(right_edge[0] - left_edge[0], 1)
    pitch = (nose[1] - top[1]) / max(chin[1] - top[1], 1)

    # iris position inside each eye (0 = one corner, 1 = other corner)
    l_iris = lm_xy(lm, 468, w, h)
    r_iris = lm_xy(lm, 473, w, h)
    l_a, l_b = lm_xy(lm, 33, w, h), lm_xy(lm, 133, w, h)
    r_a, r_b = lm_xy(lm, 362, w, h), lm_xy(lm, 263, w, h)
    l_ratio = (l_iris[0] - l_a[0]) / max(l_b[0] - l_a[0], 1)
    r_ratio = (r_iris[0] - r_a[0]) / max(r_b[0] - r_a[0], 1)
    gaze = (l_ratio + r_ratio) / 2
    return yaw, pitch, gaze


def draw_corner_box(img, x1, y1, x2, y2, color, t=2, L=26):
    for (px, py, dx, dy) in [(x1, y1, 1, 1), (x2, y1, -1, 1),
                             (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        cv2.line(img, (px, py), (px + dx * L, py), color, t)
        cv2.line(img, (px, py), (px, py + dy * L), color, t)


def panel(img, x, y, w, h, alpha=0.55):
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), DARK, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    cv2.rectangle(img, (x, y), (x + w, y + h), CYAN, 1)


def log_event(reason):
    new = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="") as f:
        wr = csv.writer(f)
        if new:
            wr.writerow(["timestamp", "violation"])
        wr.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), reason])


# ------------------------------------------------------------------ MAIN
def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("Cannot open camera.")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

    face_mesh = mp.solutions.face_mesh.FaceMesh(
        max_num_faces=3,
        refine_landmarks=True,            # needed for iris landmarks
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    beeper = Beeper()
    if SAVE_EVIDENCE:
        os.makedirs(EVIDENCE_DIR, exist_ok=True)

    # calibration baseline
    calib = []
    base_yaw, base_pitch, base_gaze = 0.5, 0.55, 0.5
    calibrating = True

    violation_start = None
    last_beep = 0.0
    total_alerts = 0
    suspicion = 0.0
    prev_t = time.time()
    flash = 0

    win = "AI Cheating Detector"
    cv2.namedWindow(win)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = face_mesh.process(rgb)

        faces = res.multi_face_landmarks or []
        reason = None
        detail = ""

        if len(faces) == 0:
            reason = "NO FACE DETECTED"
        elif len(faces) > 1:
            reason = "MULTIPLE PEOPLE"

        # use the first face for pose
        if faces:
            lm = faces[0].landmark
            xs = [p.x * w for p in lm]
            ys = [p.y * h for p in lm]
            x1, y1, x2, y2 = int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
            yaw, pitch, gaze = head_and_gaze(lm, w, h)

            if calibrating:
                calib.append((yaw, pitch, gaze))
                if len(calib) >= CALIBRATION_FRAMES:
                    base_yaw, base_pitch, base_gaze = np.mean(calib, axis=0)
                    calibrating = False
            elif reason is None:
                dy, dp, dg = yaw - base_yaw, pitch - base_pitch, gaze - base_gaze
                if dy < -YAW_LIMIT:
                    reason = "LOOKING RIGHT"
                elif dy > YAW_LIMIT:
                    reason = "LOOKING LEFT"
                elif dp > PITCH_LIMIT:
                    reason = "HEAD DOWN"
                elif dp < -PITCH_LIMIT:
                    reason = "HEAD UP"
                elif abs(dg) > GAZE_LIMIT:
                    reason = "EYES AWAY"
                detail = f"yaw {dy:+.2f}  pitch {dp:+.2f}  gaze {dg:+.2f}"

            # face boxes
            for i, fl in enumerate(faces):
                fx = [p.x * w for p in fl.landmark]
                fy = [p.y * h for p in fl.landmark]
                col = RED if (reason and i == 0) or len(faces) > 1 else GREEN
                draw_corner_box(frame, int(min(fx)) - 10, int(min(fy)) - 10,
                                int(max(fx)) + 10, int(max(fy)) + 10, col, 2)
            # iris dots
            for idx in (468, 473):
                p = lm_xy(lm, idx, w, h).astype(int)
                cv2.circle(frame, tuple(p), 3, CYAN, -1)

        now = time.time()
        dt = now - prev_t
        prev_t = now

        # violation timer + suspicion score
        alarm = False
        if reason and not calibrating:
            if violation_start is None:
                violation_start = now
            held = now - violation_start
            suspicion = min(100.0, suspicion + dt * 25)
            if held >= HOLD_SECONDS:
                alarm = True
        else:
            violation_start = None
            suspicion = max(0.0, suspicion - dt * 15)

        if alarm and now - last_beep >= BEEP_COOLDOWN:
            beeper.play()
            last_beep = now
            total_alerts += 1
            flash = 8
            log_event(reason)
            if SAVE_EVIDENCE:
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                cv2.imwrite(f"{EVIDENCE_DIR}/{stamp}_{reason.replace(' ', '_')}.jpg", frame)

        # ---------------------------------------------------------- HUD
        if flash > 0:
            red = np.zeros_like(frame)
            red[:] = (0, 0, 255)
            frame = cv2.addWeighted(frame, 0.8, red, 0.2, 0)
            flash -= 1

        panel(frame, 10, 10, w - 20, 44)
        cv2.putText(frame, "AI CHEATING DETECTOR", (24, 40),
                    cv2.FONT_HERSHEY_DUPLEX, 0.8, CYAN, 1, cv2.LINE_AA)
        cv2.putText(frame, f"FACES: {len(faces)}   ALERTS: {total_alerts}",
                    (w - 330, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1, cv2.LINE_AA)

        # status banner
        if calibrating:
            txt, col = f"CALIBRATING... LOOK AT SCREEN ({len(calib)}/{CALIBRATION_FRAMES})", ORANGE
        elif alarm:
            txt, col = f"!! CHEATING ALERT: {reason} !!", RED
        elif reason:
            txt, col = f"WARNING: {reason}", ORANGE
        else:
            txt, col = "STATUS: NORMAL", GREEN
        panel(frame, 10, h - 90, w - 20, 80)
        cv2.putText(frame, txt, (28, h - 52), cv2.FONT_HERSHEY_DUPLEX, 0.9, col, 2, cv2.LINE_AA)
        cv2.putText(frame, detail, (28, h - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (170, 170, 170), 1, cv2.LINE_AA)

        # suspicion bar (right side)
        bx, by, bh = w - 50, 80, h - 200
        cv2.rectangle(frame, (bx, by), (bx + 20, by + bh), (60, 60, 60), 1)
        fill = int(bh * suspicion / 100)
        bar_col = GREEN if suspicion < 35 else ORANGE if suspicion < 70 else RED
        cv2.rectangle(frame, (bx + 2, by + bh - fill), (bx + 18, by + bh - 1), bar_col, -1)
        cv2.putText(frame, "RISK", (bx - 6, by - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)
        cv2.putText(frame, f"{int(suspicion)}%", (bx - 6, by + bh + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, bar_col, 1, cv2.LINE_AA)

        if DISPLAY_SCALE != 1.0:
            frame = cv2.resize(frame, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE)
        cv2.imshow(win, frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("c"):
            calib.clear()
            calibrating = True
        if key == ord("r"):
            total_alerts = 0
            suspicion = 0.0

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
