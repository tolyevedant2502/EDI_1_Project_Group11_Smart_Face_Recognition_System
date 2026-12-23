"""Unify the original modules with explicit quality and spoof gates."""
from functools import lru_cache
from time import perf_counter
from threading import RLock
import cv2
import numpy as np
from face_detection import create_face_detector, detect_faces
from image_quality import assess
from anti_spoofing import evaluate
from arcface_model import get_faces, embedding
from face_recognition import decide
from explanable_ai import explain_result
import database

_detector_lock = RLock()

@lru_cache(maxsize=1)
def detector():
    return create_face_detector()

def decode_image(raw):
    if not raw or len(raw) > 10*1024*1024:
        raise ValueError("Select an image no larger than 10 MB.")
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError("Could not decode the image. Use JPG or PNG.")
    if max(image.shape[:2]) > 1600:
        ratio = 1600/max(image.shape[:2])
        image = cv2.resize(image, None, fx=ratio,fy=ratio,interpolation=cv2.INTER_AREA)
    return image

def analyze(frame, mode="recognize", match=0.50, uncertain=0.35, margin=0.05):
    started = perf_counter()
    result = {"status":"PENDING", "quality":None, "spoof":None, "spoof_score":None,
              "score":None, "second_score":None, "profile":None, "candidate":None,
              "bbox":None, "confidence":None, "embedding":None, "explanation":"",
              "seconds":None, "face_count":None, "stage":"Face detection"}
    def done(status, explanation):
        result.update(status=status, explanation=explanation, seconds=round(perf_counter()-started, 3))
        return result
    try:
        with _detector_lock:
            cascade, kind = detector()
            boxes = detect_faces(cascade, kind, frame)
        result["face_count"] = len(boxes)
        if len(boxes) != 1:
            return done("RECAPTURE", "No face detected." if not boxes else "Multiple faces detected. Show exactly one face.")
        box = boxes[0]
        result["bbox"] = box
        result["stage"] = "Image quality"
        quality = assess(frame, box)
        result["quality"] = quality
        if mode == "quality":
            return done("QUALITY GOOD" if quality.usable else "RECAPTURE", explain_result(quality))
        if not quality.usable:
            return done("RECAPTURE", explain_result(quality))
        result["stage"] = "Anti-spoofing"
        real, confidence = evaluate(frame, box)
        result["spoof"], result["spoof_score"] = ("REAL FACE" if real else "SPOOF DETECTED"), confidence
        if not real:
            return done("SPOOF DETECTED", "FasNet classified the captured face as a spoof. Identity comparison was stopped.")
        if mode == "spoof":
            return done("REAL FACE", "FasNet classified the face as real; this is a model assessment, not proof of liveness.")
        result["stage"] = "ArcFace embedding"
        faces = get_faces(frame)
        if len(faces) != 1:
            return done("RECAPTURE", "ArcFace detected a different number of faces. Capture again.")
        face = faces[0]
        x1,y1,x2,y2 = map(int, face.bbox)
        x,y,w,h = box
        overlap = max(0,min(x+w,x2)-max(x,x1))*max(0,min(y+h,y2)-max(y,y1))
        if overlap / max(1,min(w*h,(x2-x1)*(y2-y1))) < 0.3:
            return done("RECAPTURE", "Face detectors did not agree on the face location. Capture again.")
        result["bbox"]=(x1,y1,x2-x1,y2-y1)
        result["confidence"]=float(face.det_score)
        quality=assess(frame,result["bbox"],face)
        result["quality"]=quality
        if not quality.usable:
            return done("RECAPTURE", explain_result(quality))
        vector=embedding(face)
        if mode == "register":
            result["embedding"]=vector
            return done("READY", "Image quality and anti-spoofing checks passed. Ready for consented registration.")
        result["stage"]="Database comparison"
        stored=database.load_embeddings()
        match_result=decide(vector,stored,match,uncertain,margin)
        result["score"]=match_result.best_score if match_result.best_name else None
        result["second_score"]=match_result.second_score if len(stored)>1 else None
        result["candidate"]=database.get_profile(match_result.best_name) if match_result.best_name else None
        result["profile"]=result["candidate"] if match_result.decision=="MATCH" else None
        # Reuse XAI quality/recognition explanation and append threshold-aware reason.
        # For no candidates, use database-aware reason rather than fictitious zero score.
        return done({"MATCH":"MATCHED","NO MATCH":"UNMATCHED","UNCERTAIN":"UNCERTAIN"}[match_result.decision],
                    ("Image quality and anti-spoofing passed. " + match_result.reason))
    except Exception as exc:
        return done("ERROR", f"{result['stage']} failed: {type(exc).__name__}: {exc}")

def annotated(frame, result):
    image=frame.copy()
    if result.get("bbox"):
        x,y,w,h = result["bbox"]
        color=(72,182,92) if result["status"] in ("MATCHED","READY","QUALITY GOOD","REAL FACE") else (28,165,235)
        cv2.rectangle(image,(x,y),(x+w,y+h),color,2)
    return cv2.cvtColor(image,cv2.COLOR_BGR2RGB)

def log_attempt(result):
    profile=result.get("profile") or {}
    quality=result.get("quality")
    database.add_history(result["status"],profile.get("participant_id"),result["score"],
        "Good" if quality and quality.usable else ("Recapture" if quality else "Not assessed"),
        result["spoof"] or "Not assessed",result["seconds"])
