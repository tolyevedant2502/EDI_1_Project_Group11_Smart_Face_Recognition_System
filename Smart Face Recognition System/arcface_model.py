"""Lazy, shared ArcFace / InsightFace CPU model used by the web pipeline."""
from functools import lru_cache
from threading import RLock
import numpy as np

MODEL_NAME = "buffalo_l"
MODEL_LOCK = RLock()

@lru_cache(maxsize=1)
def load_model():
    from insightface.app import FaceAnalysis
    model = FaceAnalysis(name=MODEL_NAME, allowed_modules=["detection", "recognition"],
                         providers=["CPUExecutionProvider"])
    model.prepare(ctx_id=-1, det_size=(640, 640))
    return model

def get_faces(frame):
    with MODEL_LOCK:
        return load_model().get(frame)

def embedding(face):
    vector = np.asarray(face.normed_embedding, dtype=np.float32).reshape(-1)
    norm = np.linalg.norm(vector)
    if vector.size != 512 or not np.isfinite(vector).all() or norm <= 1e-12:
        raise ValueError("ArcFace did not return a valid 512-dimensional embedding.")
    return vector / norm
