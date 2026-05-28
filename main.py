"""
Reconnaissance de la Langue des Signes Américaine (ASL) en temps réel.

Commandes :
  Q / Échap  — Quitter
  S          — Sauvegarder une capture d'écran
"""

import os
import sys
import time

os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import numpy as np

from detector import DetectionResult, SignDetector

# ---------------------------------------------------------------------------
# Configuration UI
# ---------------------------------------------------------------------------

PANEL_W   = 310
FONT      = cv2.FONT_HERSHEY_SIMPLEX
WIN_TITLE = "Reconnaissance Langue des Signes ASL"


def _text(img, txt, pos, scale, color, thick=1):
    cv2.putText(img, txt, pos, FONT, scale, color, thick, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Dessin du panneau
# ---------------------------------------------------------------------------

def draw_panel(frame: np.ndarray, result: DetectionResult, fps: int) -> np.ndarray:
    h, w = frame.shape[:2]

    # Fond semi-transparent
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (PANEL_W, h), (12, 12, 18), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    cv2.line(frame, (PANEL_W, 0), (PANEL_W, h), (50, 50, 70), 1)

    y = 36
    _text(frame, "SIGNE ASL", (14, y), 0.65, (220, 220, 235), 2)
    y += 10
    cv2.line(frame, (14, y), (PANEL_W - 14, y), (55, 55, 75), 1)

    # FPS + statut visage
    y += 22
    _text(frame, f"FPS : {fps}", (14, y), 0.44, (110, 110, 140), 1)
    y += 20
    if result.face_detected:
        _text(frame, "Visage detecte", (14, y), 0.46, (60, 200, 90), 1)
    else:
        _text(frame, "Aucun visage", (14, y), 0.46, (80, 80, 180), 1)

    # Signe détecté
    y += 40
    _text(frame, "Signe detecte", (14, y), 0.50, (190, 190, 215), 1)
    y += 6
    cv2.line(frame, (14, y), (PANEL_W - 14, y), (40, 40, 62), 1)

    if result.detected_sign:
        sign_label, sign_conf = result.detected_sign
        y += 50
        _text(frame, sign_label.upper(), (14, y), 1.0, (255, 210, 60), 3)
        y += 26
        bar_w = int((PANEL_W - 28) * sign_conf)
        cv2.rectangle(frame, (14, y), (14 + PANEL_W - 28, y + 10), (35, 35, 50), -1)
        cv2.rectangle(frame, (14, y), (14 + bar_w,        y + 10), (200, 160, 40), -1)
        _text(frame, f"{sign_conf * 100:.0f}%", (14 + PANEL_W - 28 + 4, y + 9),
              0.40, (190, 155, 40), 1)
    else:
        y += 40
        _text(frame, "En attente...", (14, y), 0.50, (110, 110, 130), 1)
        y += 18
        _text(frame, "(montrez un signe)", (14, y), 0.36, (80, 80, 100), 1)

    # Légende
    _text(frame, "[Q] Quitter   [S] Capture", (14, h - 14), 0.36, (90, 90, 115), 1)
    return frame


def draw_sign_overlay(frame: np.ndarray, result: DetectionResult) -> np.ndarray:
    """Affiche le signe en grand dans le coin supérieur droit de la zone vidéo."""
    if not result.detected_sign:
        return frame
    label, conf = result.detected_sign
    h, w = frame.shape[:2]
    (tw, th), _ = cv2.getTextSize(label.upper(), FONT, 1.0, 3)
    bx = w - tw - 24
    by = 12
    overlay = frame.copy()
    cv2.rectangle(overlay, (bx - 10, by), (w - 8, by + th + 20), (10, 10, 15), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
    _text(frame, label.upper(), (bx, by + th + 6), 1.0, (255, 210, 60), 3)
    return frame


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------

def main():
    print("Initialisation…")
    print("Appuyez sur [Q] ou [Échap] pour quitter, [S] pour une capture d'écran.\n")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Erreur : impossible d'ouvrir la webcam.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    detector = SignDetector()

    cv2.namedWindow(WIN_TITLE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_TITLE, 1280, 720)

    fps_counter  = 0
    fps_display  = 0
    fps_timer    = time.time()
    screenshot_n = 0

    print("Démarrage !")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Erreur : impossible de lire depuis la caméra.")
            break

        frame  = cv2.flip(frame, 1)
        result = detector.process_frame(frame)
        frame  = draw_panel(frame, result, fps_display)
        frame  = draw_sign_overlay(frame, result)

        fps_counter += 1
        if time.time() - fps_timer >= 1.0:
            fps_display = fps_counter
            fps_counter = 0
            fps_timer   = time.time()

        cv2.imshow(WIN_TITLE, frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        elif key in (ord("s"), ord("S")):
            screenshot_n += 1
            fname = f"capture_{screenshot_n:03d}.jpg"
            cv2.imwrite(fname, frame)
            print(f"Capture sauvegardée : {fname}")

    print("Fermeture.")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
