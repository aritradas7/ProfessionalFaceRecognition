import os
import cv2
import numpy as np
from insightface.app import FaceAnalysis

# --------------------------------------------
# Configuration
# --------------------------------------------

IMAGE_DIR = "database"
OUTPUT_FILE = "embeddings/faces.npz"

# --------------------------------------------
# Initialize InsightFace
# --------------------------------------------

app = FaceAnalysis(
    providers=["CPUExecutionProvider"]
)

app.prepare(
    ctx_id=-1,
    det_size=(640, 640)
)

# --------------------------------------------
# Database
# --------------------------------------------

embeddings = []
labels = []

print("=" * 50)
print("Building Face Database")
print("=" * 50)

files = sorted(os.listdir(IMAGE_DIR))

for filename in files:

    if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    path = os.path.join(IMAGE_DIR, filename)

    image = cv2.imread(path)

    if image is None:
        print(f"Cannot read {filename}")
        continue

    faces = app.get(image)

    if len(faces) == 0:
        print(f"No face found : {filename}")
        continue

    if len(faces) > 1:
        print(f"Multiple faces found : {filename}")
        continue

    face = faces[0]

    embeddings.append(face.embedding)

    person_name = os.path.splitext(filename)[0]

    labels.append(person_name)

    print(f"Added : {person_name}")

# --------------------------------------------
# Save
# --------------------------------------------

embeddings = np.array(embeddings)

labels = np.array(labels)

os.makedirs("embeddings", exist_ok=True)

np.savez(
    OUTPUT_FILE,
    embeddings=embeddings,
    labels=labels
)

print()
print("=" * 50)
print(f"Saved {len(labels)} identities")
print(f"Database : {OUTPUT_FILE}")
print("=" * 50)