import sys, sqlite3, cv2, numpy as np
from insightface.app import FaceAnalysis

# Only load detection + recognition (skips landmark/age/gender models)
app = FaceAnalysis(name="buffalo_s",
                   allowed_modules=["detection", "recognition"],
                   providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1, det_size=(320, 320))  # small detector input

db = sqlite3.connect("faces.db")
db.execute("CREATE TABLE IF NOT EXISTS embeddings (name TEXT, vector BLOB)")

def register(name, path):
    img = cv2.imread(path)
    faces = app.get(img) if img is not None else []
    if len(faces) != 1:
        return print("Need a readable photo with exactly one face")
    db.execute("INSERT INTO embeddings VALUES (?, ?)",
               (name, faces[0].normed_embedding.tobytes()))
    db.commit()
    print("Registered", name)

def recognize(skip=5, scale=0.5, threshold=0.4):
    rows = db.execute("SELECT * FROM embeddings").fetchall()
    names = [r[0] for r in rows]
    matrix = (np.stack([np.frombuffer(r[1], np.float32) for r in rows])
              if rows else None)

    cam = cv2.VideoCapture(0)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    results, i = [], 0
    while True:
        ok, frame = cam.read()
        if not ok:
            break

        if i % skip == 0:  # heavy work only every few frames
            small = cv2.resize(frame, None, fx=scale, fy=scale)
            results = []
            for face in app.get(small):
                label, score = "Unknown", 0.0
                if matrix is not None:
                    sims = matrix @ face.normed_embedding  # one matrix op
                    best = int(sims.argmax())
                    score = float(sims[best])
                    if score >= threshold:
                        label = names[best]
                box = (face.bbox / scale).astype(int)
                results.append((box, f"{label} {score:.2f}"))
        i += 1

        for (x1, y1, x2, y2), text in results:  # cheap: redraw last results
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, text, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Faces (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cam.release()
    cv2.destroyAllWindows()

if len(sys.argv) == 3:
    register(sys.argv[1], sys.argv[2])
else:
    recognize()