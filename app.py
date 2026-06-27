"""
Professional Face Recognition System

Author : Aritra Das
"""

import time
import cv2

from camera import Camera
from recognizer import FaceRecognizer
from tracker import Tracker
from renderer import Renderer


def main():

    print("-------------------------------------")
    print("Professional Face Recognition System")
    print("-------------------------------------")

    # ------------------------------------
    # Initialize Modules
    # ------------------------------------

    camera = Camera().start()

    recognizer = FaceRecognizer().start()

    tracker = Tracker()

    renderer = Renderer()

    prev_time = time.time()

    fps = 0

    # ------------------------------------
    # Main Loop
    # ------------------------------------

    while True:

        frame = camera.read()

        if frame is None:
            continue

        # --------------------------------
        # Send frame to recognizer
        # --------------------------------

        recognizer.update_frame(frame)

        # --------------------------------
        # Receive latest detections
        # --------------------------------

        detections = recognizer.get_results()

        # --------------------------------
        # Update tracker
        # --------------------------------

        tracker.update(detections)

        tracks = tracker.get_tracks()

        # --------------------------------
        # FPS
        # --------------------------------

        current = time.time()

        fps = 1 / (current - prev_time)

        prev_time = current

        renderer.set_fps(fps)

        renderer.draw(frame, tracks)

        # --------------------------------
        # Show
        # --------------------------------

        cv2.imshow(
            "Professional Face Recognition",
            frame
        )

        key = cv2.waitKey(1)

        if key == ord("q"):
            break

    # ------------------------------------
    # Cleanup
    # ------------------------------------

    recognizer.stop()

    camera.stop()

    cv2.destroyAllWindows()


if __name__ == "__main__":

    main()