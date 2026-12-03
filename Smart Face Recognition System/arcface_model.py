import cv2
import numpy as np
from insightface.app import FaceAnalysis

# Step 1: Load pretrained ArcFace model
app = FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"]
)

# Step 2: Prepare the model
app.prepare(
    ctx_id=-1,
    det_size=(640, 640)
)

# Step 3: Read input image
img = cv2.imread("person.jpg")

# Check whether image is loaded
if img is None:
    print("Error: Image not found!")
    exit()

# Step 4: Detect faces
faces = app.get(img)

# Step 5: Check whether face is detected
if len(faces) == 0:
    print("No face detected!")
else:

    # Select the largest detected face
    face = max(
        faces,
        key=lambda f: (f.bbox[2]-f.bbox[0]) *
                      (f.bbox[3]-f.bbox[1])
    )

    # Step 6: Extract 512-D embedding
    embedding = face.normed_embedding

    # Step 7: Display results
    print("Face detected successfully!")
    print("Embedding generated successfully!")

    print("Vector size:", len(embedding))
    print("Face Embedding:")
    print(embedding)