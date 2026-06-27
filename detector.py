import cv2
import numpy as np
import time
from insightface.app import FaceAnalysis

# --------------------------------------------------------
# Load Face Database
# --------------------------------------------------------

db = np.load("embeddings/faces.npz", allow_pickle=True)

known_embeddings = db["embeddings"].astype(np.float32)
known_labels = db["labels"]

# Normalize once
known_embeddings /= np.linalg.norm(
    known_embeddings,
    axis=1,
    keepdims=True
)

# --------------------------------------------------------
# Recognition Function
# --------------------------------------------------------

def recognize_face(face_embedding, threshold=0.55):

    emb = face_embedding.astype(np.float32)
    emb /= np.linalg.norm(emb)

    similarities = known_embeddings @ emb

    best_index = np.argmax(similarities)

    score = similarities[best_index]

    if score >= threshold:
        return known_labels[best_index], score

    return "Unknown", score


# --------------------------------------------------------
# InsightFace
# --------------------------------------------------------

app = FaceAnalysis(
    providers=["CPUExecutionProvider"]
)

app.prepare(
    ctx_id=-1,
    det_size=(640,640)
)

# --------------------------------------------------------
# Camera
# --------------------------------------------------------

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_FRAME_WIDTH,640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
cap.set(cv2.CAP_PROP_BUFFERSIZE,1)

# --------------------------------------------------------
# Variables
# --------------------------------------------------------

faces = []

frame_counter = 0

prev_time = time.time()

fps = 0

# --------------------------------------------------------
# Main Loop
# --------------------------------------------------------

while True:

    ok, frame = cap.read()

    if not ok:
        break

    frame_counter += 1

    # ----------------------------------------------------
    # Detect only every 6th frame
    # ----------------------------------------------------

    if frame_counter % 6 == 0:

        small = cv2.resize(
            frame,
            None,
            fx=0.5,
            fy=0.5
        )

        faces = app.get(small)

    # ----------------------------------------------------
    # Draw
    # ----------------------------------------------------

    for face in faces:

        x1,y1,x2,y2 = map(int, face.bbox)

        # Scale back

        x1 *= 2
        y1 *= 2
        x2 *= 2
        y2 *= 2

        age = int(face.age)
        gender = "Male" if face.gender==1 else "Female"

        name,score = recognize_face(face.embedding)

        color = (0,255,0)

        if name=="Unknown":
            color=(0,0,255)

        cv2.rectangle(
            frame,
            (x1,y1),
            (x2,y2),
            color,
            2
        )

        cv2.putText(
            frame,
            f"{name}",
            (x1,y1-35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2
        )

        cv2.putText(
            frame,
            f"{gender}, {age}",
            (x1,y1-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            color,
            2
        )


    cv2.imshow("Professional Face Recognition", frame)

    if cv2.waitKey(1)==ord("q"):
        break

cap.release()
cv2.destroyAllWindows()