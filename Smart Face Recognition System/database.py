"""Register faces and recognize them from a webcam using SQLite embeddings."""

from __future__ import annotations

import importlib
import os
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any

# These variables must be set before InsightFace imports onnxruntime.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

# The XAI module is one directory above this script.  Adding the project root
# makes the import work whether this file is launched from the project root or
# from the Smart Face Recognition System directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import cv2
except ImportError as error:  # Keep import-time failures understandable.
    cv2 = None
    _CV2_IMPORT_ERROR = error
else:
    _CV2_IMPORT_ERROR = None

try:
    import numpy as np
except ImportError as error:  # Keep import-time failures understandable.
    np = None
    _NUMPY_IMPORT_ERROR = error
else:
    _NUMPY_IMPORT_ERROR = None


DATABASE_PATH = Path(__file__).resolve().with_name("faces.db")
WINDOW_NAME = "XAI Face Recognition"


def _open_database() -> sqlite3.Connection:
    connection = sqlite3.connect(DATABASE_PATH)
    connection.execute(
        "CREATE TABLE IF NOT EXISTS embeddings "
        "(name TEXT NOT NULL, vector BLOB NOT NULL)"
    )
    connection.commit()
    return connection


db = _open_database()
app: Any = None


def _require_image_runtime() -> None:
    if cv2 is None:
        raise RuntimeError(
            "OpenCV is required. Install opencv-python before running face recognition."
        ) from _CV2_IMPORT_ERROR
    if np is None:
        raise RuntimeError(
            "NumPy is required. Install numpy before running face recognition."
        ) from _NUMPY_IMPORT_ERROR


def _get_face_app() -> Any:
    """Create InsightFace only when registration or recognition is requested."""
    global app
    if app is not None:
        return app

    try:
        from insightface.app import FaceAnalysis
    except ImportError as error:
        raise RuntimeError(
            "InsightFace is required. Install insightface and its model dependencies."
        ) from error

    app = FaceAnalysis(
        name="buffalo_s",
        allowed_modules=["detection", "recognition"],
        providers=["CPUExecutionProvider"],
    )
    app.prepare(ctx_id=-1, det_size=(256, 256))
    return app


def generate_explanation(
    frame: Any,
    face: Any,
    best_score: float,
    second_score: float,
    best_name: str | None,
) -> dict[str, Any]:
    """Load the explanation module with support for either filename casing."""
    try:
        module = importlib.import_module("explanable_ai")
    except ModuleNotFoundError as error:
        if error.name != "explanable_ai":
            raise
        module = importlib.import_module("explanable_AI")

    return module.generate_explanation(
        frame,
        face,
        best_score,
        second_score,
        best_name,
    )


def _normalise_embedding(value: Any) -> Any | None:
    """Return a finite unit vector suitable for storage or comparison."""
    _require_image_runtime()
    assert np is not None

    try:
        embedding = np.asarray(value, dtype=np.float32).reshape(-1)
    except (TypeError, ValueError):
        return None

    if embedding.size == 0 or not np.all(np.isfinite(embedding)):
        return None

    norm = float(np.linalg.norm(embedding))
    if not np.isfinite(norm) or norm <= 1e-12:
        return None
    return embedding / norm


def _load_database() -> dict[str, list[Any]]:
    """Load valid stored embeddings, ignoring corrupt rows safely."""
    _require_image_runtime()
    assert np is not None

    people: dict[str, list[Any]] = {}
    rows = db.execute("SELECT name, vector FROM embeddings").fetchall()
    for name, vector in rows:
        try:
            raw_embedding = np.frombuffer(vector, dtype=np.float32).copy()
        except (TypeError, ValueError):
            continue

        embedding = _normalise_embedding(raw_embedding)
        if embedding is not None and name is not None:
            people.setdefault(str(name), []).append(embedding)
    return people


def _best_match(face: Any, people: dict[str, list[Any]]) -> tuple[str | None, float, float]:
    """Return the best person score and the next-best person score."""
    _require_image_runtime()
    assert np is not None

    probe = _normalise_embedding(getattr(face, "normed_embedding", None))
    if probe is None or not people:
        return None, 0.0, 0.0

    scores: dict[str, float] = {}
    for name, embeddings in people.items():
        valid_scores = [
            float(np.dot(probe, embedding))
            for embedding in embeddings
            if embedding.shape == probe.shape
        ]
        if valid_scores:
            scores[name] = max(valid_scores)

    if not scores:
        return None, 0.0, 0.0

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    best_name, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    return best_name, best_score, second_score


def register(name: str, path: str | os.PathLike[str]) -> bool:
    """Register exactly one face from an image file."""
    _require_image_runtime()
    assert cv2 is not None

    clean_name = str(name).strip()
    if not clean_name:
        print("Please provide a non-empty name")
        return False

    image_path = Path(path).expanduser()
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"Unable to read image: {image_path}")
        return False

    faces = _get_face_app().get(image)
    if len(faces) != 1:
        print("Need a readable photo with exactly one face")
        return False

    embedding = _normalise_embedding(getattr(faces[0], "normed_embedding", None))
    if embedding is None:
        print("The detected face did not provide a valid embedding")
        return False

    db.execute(
        "INSERT INTO embeddings (name, vector) VALUES (?, ?)",
        (clean_name, sqlite3.Binary(embedding.tobytes())),
    )
    db.commit()
    print(f"Registered {clean_name}")
    return True


def _display_bbox(face: Any, scale: float, frame_shape: tuple[int, ...]) -> Any | None:
    """Convert a detection box back to the full webcam frame safely."""
    _require_image_runtime()
    assert np is not None

    try:
        box = np.asarray(face.bbox, dtype=float).reshape(-1)
    except (AttributeError, TypeError, ValueError):
        return None
    if box.size < 4 or not np.all(np.isfinite(box[:4])):
        return None

    height, width = frame_shape[:2]
    x1, y1, x2, y2 = np.rint(box[:4] / scale).astype(int)
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(0, min(width - 1, x2))
    y2 = max(0, min(height - 1, y2))
    return x1, y1, x2, y2


def recognize(
    scale: float = 0.4,
    active_gap: float = 0.5,
    idle_gap: float = 1.5,
    display_fps: float = 15,
) -> None:
    """Recognize one face at a time and display its explanation."""
    _require_image_runtime()
    assert cv2 is not None

    if not 0 < scale <= 1:
        raise ValueError("scale must be greater than 0 and at most 1")
    if display_fps <= 0:
        raise ValueError("display_fps must be greater than 0")
    if active_gap < 0 or idle_gap < 0:
        raise ValueError("active_gap and idle_gap cannot be negative")

    people = _load_database()
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        camera.release()
        print("Unable to access webcam")
        return

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    results: list[tuple[Any, str, str]] = []
    detected_faces: list[Any] = []
    last_run = 0.0
    gap = idle_gap
    delay = max(1, int(1000 / display_fps))

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Unable to read webcam frame")
                break

            now = time.monotonic()
            if now - last_run >= gap:
                small = cv2.resize(
                    frame,
                    None,
                    fx=scale,
                    fy=scale,
                    interpolation=cv2.INTER_AREA,
                )
                detected_faces = _get_face_app().get(small)
                results = []

                if not detected_faces:
                    print("XAI: No face detected.")
                elif len(detected_faces) > 1:
                    print("XAI: Multiple faces detected. Please show only one face.")
                else:
                    face = detected_faces[0]
                    best_name, best_score, second_score = _best_match(face, people)
                    explanation = generate_explanation(
                        small,
                        face,
                        best_score,
                        second_score,
                        best_name,
                    )

                    print("\n------ XAI EXPLANATION ------")
                    print("Status:", explanation["status"])
                    print("Image Quality:")
                    for reason in explanation["quality"]:
                        print("-", reason)
                    print("Recognition:", explanation["recognition"])
                    print("Explanation:", explanation["explanation"])
                    print("-----------------------------")

                    bbox = _display_bbox(face, scale, frame.shape)
                    if bbox is not None:
                        results.append(
                            (
                                bbox,
                                str(explanation["status"]),
                                str(explanation["explanation"]),
                            )
                        )

                last_run = time.monotonic()
                gap = active_gap if detected_faces else idle_gap

            for (x1, y1, x2, y2), status, reason in results:
                if status == "MATCH":
                    color = (0, 180, 0)
                elif status == "UNCERTAIN":
                    color = (0, 165, 255)
                else:
                    color = (0, 0, 255)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame,
                    status,
                    (x1, max(25, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )
                short_reason = reason if len(reason) <= 85 else reason[:82] + "..."
                cv2.putText(
                    frame,
                    short_reason,
                    (x1, min(frame.shape[0] - 10, y2 + 22)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    color,
                    1,
                )

            cv2.imshow(WINDOW_NAME, frame)
            if cv2.waitKey(delay) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) == 2:
        return 0 if register(args[0], args[1]) else 1
    if args and args[0] in {"-h", "--help"}:
        print("Usage: database.py [NAME IMAGE_PATH]")
        return 0
    recognize()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        db.close()
