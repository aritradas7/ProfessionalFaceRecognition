"""
High-speed threaded webcam.

Author: Aritra Das
"""

import cv2
import threading

from config import *


class Camera:

    def __init__(self):

        self.cap = cv2.VideoCapture(
            CAMERA_INDEX,
            CAMERA_BACKEND
        )

        self.cap.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            FRAME_WIDTH
        )

        self.cap.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            FRAME_HEIGHT
        )

        self.cap.set(
            cv2.CAP_PROP_BUFFERSIZE,
            BUFFER_SIZE
        )

        self.running = False

        self.frame = None

        self.lock = threading.Lock()

        self.thread = None

    def start(self):

        self.running = True

        self.thread = threading.Thread(
            target=self.update,
            daemon=True
        )

        self.thread.start()

        return self

    def update(self):

        while self.running:

            ok, frame = self.cap.read()

            if not ok:
                continue

            with self.lock:

                self.frame = frame

    def read(self):

        with self.lock:

            if self.frame is None:
                return None

            return self.frame.copy()

    def stop(self):

        self.running = False

        if self.thread:
            self.thread.join()

        self.cap.release()