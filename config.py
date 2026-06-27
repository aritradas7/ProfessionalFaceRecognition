"""
Global configuration for the Face Recognition System.
"""

from pathlib import Path
import cv2

# -------------------------------------------------------
# Project
# -------------------------------------------------------

PROJECT_ROOT = Path(__file__).parent

DATABASE_DIR = PROJECT_ROOT / "database"

EMBEDDING_FILE = PROJECT_ROOT / "embeddings" / "faces.npz"

MODELS_DIR = PROJECT_ROOT / "models"

# -------------------------------------------------------
# Camera
# -------------------------------------------------------

CAMERA_INDEX = 0

CAMERA_BACKEND = cv2.CAP_DSHOW

FRAME_WIDTH = 640

FRAME_HEIGHT = 480

FPS = 30

BUFFER_SIZE = 1

# -------------------------------------------------------
# InsightFace
# -------------------------------------------------------

DETECTION_SIZE = (640, 640)

PROVIDER = "CPUExecutionProvider"

# -------------------------------------------------------
# Recognition
# -------------------------------------------------------

SIMILARITY_THRESHOLD = 0.55

# -------------------------------------------------------
# Performance
# -------------------------------------------------------

RECOGNITION_INTERVAL = 6

QUEUE_SIZE = 1

# -------------------------------------------------------
# Drawing
# -------------------------------------------------------

FONT = cv2.FONT_HERSHEY_SIMPLEX

FONT_SCALE = 0.65

FONT_THICKNESS = 2

GREEN = (0,255,0)

RED = (0,0,255)

BLUE = (255,0,0)