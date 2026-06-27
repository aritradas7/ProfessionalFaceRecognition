"""
database.py

Face database manager.

Author: Aritra Das
"""

import numpy as np

from config import *


class FaceDatabase:

    def __init__(self):

        self.embeddings = None
        self.labels = None

        self.load()

    # --------------------------------------------------
    # Load database
    # --------------------------------------------------

    def load(self):

        db = np.load(
            EMBEDDING_FILE,
            allow_pickle=True
        )

        self.embeddings = db["embeddings"].astype(np.float32)

        self.labels = db["labels"]

        # Normalize once

        self.embeddings /= np.linalg.norm(
            self.embeddings,
            axis=1,
            keepdims=True
        )

        print("-----------------------------------")
        print("Face database loaded")
        print(f"People : {len(self.labels)}")
        print("-----------------------------------")

    # --------------------------------------------------
    # Recognition
    # --------------------------------------------------

    def recognize(
        self,
        embedding,
        threshold=SIMILARITY_THRESHOLD
    ):

        emb = embedding.astype(np.float32)

        emb /= np.linalg.norm(emb)

        similarities = self.embeddings @ emb

        best_index = np.argmax(similarities)

        score = similarities[best_index]

        if score >= threshold:

            return (
                self.labels[best_index],
                float(score)
            )

        return (
            "Unknown",
            float(score)
        )

    # --------------------------------------------------
    # Reload
    # --------------------------------------------------

    def reload(self):

        self.load()

    # --------------------------------------------------
    # Count
    # --------------------------------------------------

    @property
    def size(self):

        return len(self.labels)