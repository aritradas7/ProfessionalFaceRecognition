"""
recognizer.py

InsightFace Recognition Thread

Author : Aritra Das
"""

import threading
import time

from insightface.app import FaceAnalysis

from config import *
from database import FaceDatabase


class FaceRecognizer:

    def __init__(self):

        # -------------------------------
        # Load InsightFace
        # -------------------------------

        self.app = FaceAnalysis(
            providers=[PROVIDER]
        )

        self.app.prepare(
            ctx_id=-1,
            det_size=DETECTION_SIZE
        )

        # -------------------------------
        # Face Database
        # -------------------------------

        self.database = FaceDatabase()

        # -------------------------------
        # Thread
        # -------------------------------

        self.running = False

        self.thread = None

        # -------------------------------
        # Shared Data
        # -------------------------------

        self.input_frame = None

        self.results = []

        self.lock = threading.Lock()

        self.frame_counter = 0

    # --------------------------------------------------------

    def start(self):

        self.running = True

        self.thread = threading.Thread(
            target=self.worker,
            daemon=True
        )

        self.thread.start()

        return self

    # --------------------------------------------------------

    def stop(self):

        self.running = False

        if self.thread:
            self.thread.join()

    # --------------------------------------------------------

    def update_frame(self, frame):

        with self.lock:

            self.input_frame = frame.copy()

    # --------------------------------------------------------

    def get_results(self):

        with self.lock:

            return self.results.copy()

    # --------------------------------------------------------

    def worker(self):

        while self.running:

            with self.lock:

                if self.input_frame is None:
                    continue

                frame = self.input_frame.copy()

            self.frame_counter += 1

            # -----------------------------------
            # Skip frames
            # -----------------------------------

            if self.frame_counter % RECOGNITION_INTERVAL != 0:

                time.sleep(0.001)

                continue

            # -----------------------------------
            # Resize
            # -----------------------------------

            small = frame

            # Use half resolution

            small = small[::2, ::2]

            faces = self.app.get(small)

            detections = []

            for face in faces:

                x1, y1, x2, y2 = map(int, face.bbox)

                x1 *= 2
                y1 *= 2
                x2 *= 2
                y2 *= 2

                gender = (
                    "Male"
                    if face.gender == 1
                    else "Female"
                )

                age = int(face.age)

                name, score = self.database.recognize(
                    face.embedding
                )

                detections.append({

                    "bbox": (x1, y1, x2, y2),

                    "name": name,

                    "score": score,

                    "gender": gender,

                    "age": age

                })

            with self.lock:

                self.results = detections

            time.sleep(0.001)