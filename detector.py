"""
Détecteur de Langue des Signes Américaine (ASL) en temps réel.

Utilise :
  - MediaPipe Tasks FaceLandmarker  → présence du visage + maillage
  - MediaPipe Tasks HandLandmarker  → landmarks des mains (84 features/frame)
  - ONNX Runtime (sign_model.onnx)  → classification de signe sur séquence de 30 frames
"""

import json
import os
import threading
import time
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# ---------------------------------------------------------------------------
# Modèles à télécharger automatiquement
# ---------------------------------------------------------------------------

_LANDMARKER_PATH = "face_landmarker.task"
_LANDMARKER_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)

_HAND_LANDMARKER_PATH = "hand_landmarker.task"
_HAND_LANDMARKER_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

_SIGN_MODEL_PATH  = "sign_model.onnx"
_SIGN_LABELS_PATH = "sign_labels.json"
_SIGN_SEQ_LEN     = 30
_SIGN_INTERVAL    = 0.3   # secondes entre deux inférences
_SIGN_CONFIDENCE  = 0.45  # seuil de confiance minimum


def _download(url: str, dest: str, name: str) -> None:
    size = "28 MB" if "face_landmarker" in url else "9 MB"
    print(f"Téléchargement de {name} (~{size})…")
    try:
        urllib.request.urlretrieve(url, dest)
        print(f"{name} téléchargé.")
    except Exception as e:
        raise RuntimeError(
            f"Impossible de télécharger {name}.\n"
            f"Téléchargez manuellement : {url}\n"
            f"et placez-le ici : {dest}"
        ) from e


# ---------------------------------------------------------------------------
# Structure de résultat
# ---------------------------------------------------------------------------

@dataclass
class DetectionResult:
    face_detected: bool = False
    detected_sign: Optional[Tuple[str, float]] = None  # (label, confidence)


# ---------------------------------------------------------------------------
# Détecteur principal
# ---------------------------------------------------------------------------

_DrawSpec     = mp_vision.drawing_utils.DrawingSpec
_Connections  = mp_vision.FaceLandmarksConnections


class SignDetector:

    def __init__(self):
        # ---- MediaPipe FaceLandmarker ----
        if not os.path.exists(_LANDMARKER_PATH):
            _download(_LANDMARKER_URL, _LANDMARKER_PATH, "face_landmarker.task")
        face_opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=_LANDMARKER_PATH),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._face_landmarker = mp_vision.FaceLandmarker.create_from_options(face_opts)

        # ---- MediaPipe HandLandmarker ----
        if not os.path.exists(_HAND_LANDMARKER_PATH):
            _download(_HAND_LANDMARKER_URL, _HAND_LANDMARKER_PATH, "hand_landmarker.task")
        hand_opts = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=_HAND_LANDMARKER_PATH),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._hand_landmarker = mp_vision.HandLandmarker.create_from_options(hand_opts)

        # ---- Modèle de signes (chargé si disponible) ----
        self._sign_session: Optional[ort.InferenceSession] = None
        self._sign_input_name: str = ""
        self._sign_labels: List[str] = []
        if os.path.exists(_SIGN_MODEL_PATH) and os.path.exists(_SIGN_LABELS_PATH):
            try:
                self._sign_session = ort.InferenceSession(
                    _SIGN_MODEL_PATH, providers=["CPUExecutionProvider"]
                )
                self._sign_input_name = self._sign_session.get_inputs()[0].name
                with open(_SIGN_LABELS_PATH, encoding="utf-8") as f:
                    self._sign_labels = json.load(f)
                print(f"Modèle de signes chargé ({len(self._sign_labels)} classes)")
            except Exception as e:
                print(f"[Signes] Modèle non disponible : {e}")
        else:
            print("[Signes] Aucun modèle trouvé — lancez sign_train.py d'abord.")

        # ---- État interne ----
        self._sign_buf: Deque[np.ndarray] = deque(maxlen=_SIGN_SEQ_LEN)
        self._detected_sign: Optional[Tuple[str, float]] = None
        self._sign_lock    = threading.Lock()
        self._sign_thread: Optional[threading.Thread] = None
        self._last_sign_time: float = 0.0

    # ------------------------------------------------------------------
    # Extraction des features mains (84 valeurs)
    # ------------------------------------------------------------------

    @staticmethod
    def _hand_features(hand_result) -> np.ndarray:
        left  = np.zeros(42, dtype=np.float32)
        right = np.zeros(42, dtype=np.float32)
        for i, handedness in enumerate(hand_result.handedness):
            label = handedness[0].display_name
            lms   = hand_result.hand_landmarks[i]
            xs    = np.array([lm.x for lm in lms], dtype=np.float32)
            ys    = np.array([lm.y for lm in lms], dtype=np.float32)
            feats = np.concatenate([xs, ys])
            if label == "Left":
                left  = feats
            else:
                right = feats
        return np.concatenate([left, right])

    # ------------------------------------------------------------------
    # Inférence signe (thread dédié)
    # ------------------------------------------------------------------

    def _infer_sign(self, sequence: np.ndarray) -> Optional[Tuple[str, float]]:
        if self._sign_session is None or not self._sign_labels:
            return None
        x      = sequence[np.newaxis].astype(np.float32)  # (1, 30, 84)
        logits = self._sign_session.run(None, {self._sign_input_name: x})[0][0]
        exp    = np.exp(logits - logits.max())
        probs  = exp / exp.sum()
        idx    = int(probs.argmax())
        conf   = float(probs[idx])
        return (self._sign_labels[idx], conf) if conf >= _SIGN_CONFIDENCE else None

    def _sign_task(self, sequence: np.ndarray) -> None:
        try:
            result = self._infer_sign(sequence)
            with self._sign_lock:
                self._detected_sign = result
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Dessin du maillage facial
    # ------------------------------------------------------------------

    def _draw_face_mesh(self, frame: np.ndarray, landmarks) -> None:
        mp_vision.drawing_utils.draw_landmarks(
            frame, landmarks,
            _Connections.FACE_LANDMARKS_CONTOURS,
            landmark_drawing_spec=None,
            connection_drawing_spec=_DrawSpec(color=(60, 180, 60), thickness=1),
            is_drawing_landmarks=False,
        )

    # ------------------------------------------------------------------
    # Point d'entrée principal
    # ------------------------------------------------------------------

    def process_frame(self, frame: np.ndarray) -> DetectionResult:
        result = DetectionResult()

        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Présence du visage
        face_det = self._face_landmarker.detect(mp_image)
        if face_det.face_landmarks:
            result.face_detected = True
            self._draw_face_mesh(frame, face_det.face_landmarks[0])

        # Landmarks des mains → buffer de séquence
        hand_det = self._hand_landmarker.detect(mp_image)
        hand_vec = self._hand_features(hand_det)
        self._sign_buf.append(hand_vec)

        if len(self._sign_buf) == _SIGN_SEQ_LEN:
            now = time.time()
            if (now - self._last_sign_time >= _SIGN_INTERVAL
                    and not (self._sign_thread and self._sign_thread.is_alive())):
                self._last_sign_time = now
                seq = np.array(list(self._sign_buf), dtype=np.float32)
                self._sign_thread = threading.Thread(
                    target=self._sign_task, args=(seq,), daemon=True
                )
                self._sign_thread.start()

        with self._sign_lock:
            result.detected_sign = self._detected_sign

        return result
