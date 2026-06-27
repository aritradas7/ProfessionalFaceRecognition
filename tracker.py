"""
tracker.py

Lightweight multi-face tracker using IoU matching.

Author : Aritra Das
"""

import math


class Track:

    def __init__(self, track_id, bbox, name, score, gender, age):

        self.id = track_id

        self.bbox = bbox

        self.name = name

        self.score = score

        self.gender = gender

        self.age = age

        self.missing = 0


class Tracker:

    def __init__(self):

        self.tracks = []

        self.next_id = 0

        self.max_missing = 8

        self.iou_threshold = 0.35

    # -----------------------------------------------------

    def iou(self, boxA, boxB):

        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        interW = max(0, xB - xA)
        interH = max(0, yB - yA)

        interArea = interW * interH

        areaA = (boxA[2]-boxA[0]) * (boxA[3]-boxA[1])
        areaB = (boxB[2]-boxB[0]) * (boxB[3]-boxB[1])

        union = areaA + areaB - interArea

        if union == 0:
            return 0

        return interArea / union

    # -----------------------------------------------------

    def update(self, detections):

        matched_tracks = set()

        matched_detections = set()

        # ---------------------------------------------
        # Match existing tracks
        # ---------------------------------------------

        for t, track in enumerate(self.tracks):

            best_iou = 0
            best_det = -1

            for d, det in enumerate(detections):

                if d in matched_detections:
                    continue

                value = self.iou(
                    track.bbox,
                    det["bbox"]
                )

                if value > best_iou:

                    best_iou = value
                    best_det = d

            if best_iou >= self.iou_threshold:

                det = detections[best_det]

                track.bbox = det["bbox"]

                track.name = det["name"]

                track.score = det["score"]

                track.gender = det["gender"]

                track.age = det["age"]

                track.missing = 0

                matched_tracks.add(t)

                matched_detections.add(best_det)

            else:

                track.missing += 1

        # ---------------------------------------------
        # Remove lost tracks
        # ---------------------------------------------

        self.tracks = [

            t for t in self.tracks

            if t.missing <= self.max_missing

        ]

        # ---------------------------------------------
        # Create new tracks
        # ---------------------------------------------

        for d, det in enumerate(detections):

            if d in matched_detections:
                continue

            self.tracks.append(

                Track(

                    self.next_id,

                    det["bbox"],

                    det["name"],

                    det["score"],

                    det["gender"],

                    det["age"]

                )

            )

            self.next_id += 1

    # -----------------------------------------------------

    def get_tracks(self):

        output = []

        for track in self.tracks:

            output.append({

                "id": track.id,

                "bbox": track.bbox,

                "name": track.name,

                "score": track.score,

                "gender": track.gender,

                "age": track.age

            })

        return output