import os
os.environ["OMP_NUM_THREADS"] = "1"        # must be set before importing onnxruntime
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"  # idle threads sleep instead of spinning

import sys, time, sqlite3, cv2, numpy as np
from insightface.app import FaceAnalysis

cv2.setNumThreads(1)

app = FaceAnalysis(name="buffalo_s",
                   allowed_modules=["detection", "recognition"],
                   providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1, det_size=(256, 256))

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

def recognize(scale=0.4, threshold=0.4,
              active_gap=0.5, idle_gap=1.5, display_fps=15):
    rows = db.execute("SELECT * FROM embeddings").fetchall()
    names = [r[0] for r in rows]
    matrix = (np.stack([np.frombuffer(r[1], np.float32) for r in rows])
              if rows else None)

    cam = cv2.VideoCapture(0)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cam.set(cv2.CAP_PROP_FPS, display_fps)
    cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    results, last_run, gap = [], 0.0, idle_gap
    delay = int(1000 / display_fps)

    while True:
        ok, frame = cam.read()
        if not ok:
            break

        now = time.time()
        if now - last_run >= gap:          # time-based, not frame-based
            small = cv2.resize(frame, None, fx=scale, fy=scale)
            results = []
            for face in app.get(small):
                label, score = "Unknown", 0.0
                if matrix is not None:
                    sims = matrix @ face.normed_embedding
                    best = int(sims.argmax())
                    score = float(sims[best])
                    if score >= threshold:
                        label = names[best]
                results.append(((face.bbox / scale).astype(int),
                                f"{label} {score:.2f}"))
            last_run = time.time()
            gap = active_gap if results else idle_gap  # back off when empty

        for (x1, y1, x2, y2), text in results:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, text, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Faces (q to quit)", frame)
        if cv2.waitKey(delay) & 0xFF == ord("q"):  # also caps the loop at ~15 FPS
            break
    cam.release()
    cv2.destroyAllWindows()

if len(sys.argv) == 3:
    register(sys.argv[1], sys.argv[2])
else:
    recognize()