"""
renderer.py

Draws all overlays on video frames.

Author : Aritra Das
"""

import cv2

from config import *


class Renderer:

    def __init__(self):

        self.fps = 0

    # ----------------------------------------------------
    # Set FPS
    # ----------------------------------------------------

    def set_fps(self, fps):

        self.fps = fps

    # ----------------------------------------------------
    # Draw all detections
    # ----------------------------------------------------

    def draw(self, frame, detections):

        for det in detections:

            x1, y1, x2, y2 = det["bbox"]

            name = det["name"]

            score = det["score"]

            gender = det["gender"]

            age = det["age"]

            color = GREEN

            if name == "Unknown":
                color = RED

            # -------------------------
            # Face Rectangle
            # -------------------------

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            # -------------------------
            # Name
            # -------------------------

            label = f"{name} ({score:.2f})"

            cv2.putText(
                frame,
                label,
                (x1, y1 - 35),
                FONT,
                FONT_SCALE,
                color,
                FONT_THICKNESS
            )

            # -------------------------
            # Age + Gender
            # -------------------------

            cv2.putText(
                frame,
                f"{gender}, {age}",
                (x1, y1 - 10),
                FONT,
                0.55,
                color,
                2
            )

        # -------------------------
        # FPS
        # -------------------------

        cv2.putText(
            frame,
            f"FPS : {self.fps:.1f}",
            (10, 30),
            FONT,
            0.75,
            BLUE,
            2
        )

        return frame