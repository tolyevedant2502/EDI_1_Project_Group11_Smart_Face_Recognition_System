"""Human-readable quality and recognition explanations for face matching."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import cv2
import numpy as np


GOOD_QUALITY_MESSAGE = (
    "Image quality is good. Face is suitable for recognition."
)


@dataclass(frozen=True)
class QualityReport:
    """Measured quality information for one detected face."""

    usable: bool
    issues: list[str]
    details: dict[str, float | str]


def _as_face_box(face: Any) -> tuple[int, int, int, int] | None:
    """Return a finite integer bounding box, or ``None`` when it is invalid."""
    try:
        box = np.asarray(getattr(face, "bbox", None), dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return None

    if box.size < 4 or not np.all(np.isfinite(box[:4])):
        return None

    return tuple(int(round(value)) for value in box[:4])


def _to_gray(image: np.ndarray) -> np.ndarray:
    """Convert BGR, BGRA, or grayscale image data to grayscale."""
    if image.ndim == 2:
        return image
    if image.ndim != 3:
        raise ValueError("The camera frame must have two or three dimensions.")

    channels = image.shape[2]
    if channels == 1:
        return image[:, :, 0]
    if channels == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if channels == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError("The camera frame must have 1, 3, or 4 channels.")


def assess_face_quality(
    frame: np.ndarray,
    face: Any,
    *,
    min_face_ratio: float = 0.02,
    min_sharpness: float = 75.0,
    min_brightness: float = 60.0,
    max_brightness: float = 200.0,
    max_eye_tilt_degrees: float = 15.0,
) -> QualityReport:
    """Assess whether one InsightFace detection is suitable for recognition.

    The function clips the crop used for measurements but still reports when
    the original detection touched the image boundary.
    """
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        return QualityReport(False, ["No camera image was received."], {})
    if frame.ndim < 2:
        return QualityReport(False, ["The camera image has an invalid shape."], {})

    height, width = frame.shape[:2]
    if height <= 0 or width <= 0:
        return QualityReport(False, ["The camera image has no usable pixels."], {})

    box = _as_face_box(face)
    if box is None:
        return QualityReport(False, ["The detected face has an invalid bounding box."], {})

    x1, y1, x2, y2 = box
    issues: list[str] = []
    details: dict[str, float | str] = {}

    if x1 <= 0 or y1 <= 0 or x2 >= width or y2 >= height:
        issues.append("Part of the face may be outside the camera frame.")

    clipped_x1 = max(0, min(width, x1))
    clipped_y1 = max(0, min(height, y1))
    clipped_x2 = max(0, min(width, x2))
    clipped_y2 = max(0, min(height, y2))
    face_width = clipped_x2 - clipped_x1
    face_height = clipped_y2 - clipped_y1

    if face_width <= 0 or face_height <= 0:
        return QualityReport(
            False,
            issues + ["The face region is incomplete or could not be measured."],
            details,
        )

    face_ratio = (face_width * face_height) / float(width * height)
    details["face_frame_percent"] = round(face_ratio * 100.0, 1)
    if face_ratio < min_face_ratio:
        issues.append("The face is too small in the image. Move closer to the camera.")

    face_crop = frame[clipped_y1:clipped_y2, clipped_x1:clipped_x2]
    try:
        gray = _to_gray(face_crop)
    except ValueError as error:
        return QualityReport(False, issues + [str(error)], details)

    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    details["sharpness"] = round(sharpness, 1)
    if sharpness < min_sharpness:
        issues.append("The face looks blurry. Hold still and capture it again.")

    brightness = float(np.mean(gray))
    details["brightness"] = round(brightness, 1)
    if brightness < min_brightness:
        issues.append("The face is too dark. Move to a brighter place.")
    elif brightness > max_brightness:
        issues.append("The face is too bright. Reduce direct light or move to shade.")

    # InsightFace's five landmarks are normally left eye, right eye, nose,
    # left mouth corner, and right mouth corner.
    keypoints = getattr(face, "kps", None)
    try:
        has_two_eyes = keypoints is not None and len(keypoints) >= 2
    except TypeError:
        has_two_eyes = False

    if has_two_eyes:
        try:
            left_eye = np.asarray(keypoints[0], dtype=float).reshape(-1)
            right_eye = np.asarray(keypoints[1], dtype=float).reshape(-1)
            if (
                left_eye.size >= 2
                and right_eye.size >= 2
                and np.all(np.isfinite(left_eye[:2]))
                and np.all(np.isfinite(right_eye[:2]))
            ):
                dx = abs(float(right_eye[0] - left_eye[0]))
                dy = abs(float(right_eye[1] - left_eye[1]))
                eye_tilt = math.degrees(math.atan2(dy, max(dx, 1e-6)))
                details["eye_tilt_degrees"] = round(eye_tilt, 1)
                if eye_tilt > max_eye_tilt_degrees:
                    issues.append("The face is tilted. Keep your eyes level with the camera.")
        except (IndexError, TypeError, ValueError):
            # A missing or malformed landmark must not make recognition crash.
            pass

    return QualityReport(usable=not issues, issues=issues, details=details)


def explain_image_quality(frame: np.ndarray, face: Any) -> list[str]:
    """Return plain-language quality messages used by the webcam UI."""
    report = assess_face_quality(frame, face)
    return report.issues if report.issues else [GOOD_QUALITY_MESSAGE]


def _safe_score(value: Any) -> float:
    """Convert a similarity score to a finite float for decision logic."""
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    return score if math.isfinite(score) else 0.0


def explain_recognition(
    best_score: Any,
    second_score: Any,
    best_name: Any,
    match_threshold: float = 0.50,
    no_match_threshold: float = 0.35,
    min_margin: float = 0.05,
) -> tuple[str, str]:
    """Explain the match decision using the same thresholds as the UI."""
    best = _safe_score(best_score)
    second = _safe_score(second_score)

    if best < no_match_threshold:
        if best_name in (None, "", "None"):
            return (
                "NO MATCH",
                "No registered face was available for a confident comparison.",
            )
        return (
            "NO MATCH",
            "The captured face does not sufficiently match any registered face. "
            f"The closest candidate is {best_name} (score {best:.2f}).",
        )

    if best < match_threshold:
        return (
            "UNCERTAIN",
            "The captured face has some similarity to a registered face, "
            "but the similarity is not high enough for a confident match.",
        )

    if (best - second) < min_margin:
        return (
            "UNCERTAIN",
            "Two registered identities have similar scores. The system "
            "cannot confidently distinguish between them.",
        )

    return (
        "MATCH",
        f"The captured face matches the registered identity {best_name} "
        "with sufficient similarity.",
    )


def generate_explanation(
    frame: np.ndarray,
    face: Any,
    best_score: Any,
    second_score: Any,
    best_name: Any,
) -> dict[str, Any]:
    """Combine image-quality and identity evidence into one UI result."""
    quality_reasons = explain_image_quality(frame, face)
    recognition_status, recognition_reason = explain_recognition(
        best_score,
        second_score,
        best_name,
    )

    quality_ok = quality_reasons == [GOOD_QUALITY_MESSAGE]
    if not quality_ok:
        final_status = "RECAPTURE"
        final_explanation = (
            "Recognition is not reliable because the image has quality issues. "
            + " ".join(quality_reasons)
        )
    else:
        final_status = recognition_status
        final_explanation = recognition_reason

    return {
        "status": final_status,
        "quality": quality_reasons,
        "recognition": recognition_status,
        "explanation": final_explanation,
    }


def explain_result(quality: QualityReport, match_result: Any = None) -> str:
    """Compatibility helper for callers using the earlier report API."""
    if not quality.usable:
        return "RETAKE IMAGE: " + " ".join(quality.issues)
    if match_result is None:
        return "Image quality is acceptable. Ready to compare the face."

    decision = str(getattr(match_result, "decision", "NO MATCH")).upper()
    score = _safe_score(getattr(match_result, "best_score", 0.0))
    second = _safe_score(getattr(match_result, "second_score", 0.0))
    if decision == "MATCH":
        return (
            f"MATCH: The image passed the quality checks. The best similarity "
            f"score is {score:.2f}, and it is sufficiently above the next "
            f"candidate's score ({second:.2f})."
        )
    if decision == "UNCERTAIN":
        return (
            f"UNCERTAIN: The image passed the quality checks, but the scores "
            f"do not support a reliable decision. Best score: {score:.2f}; "
            f"next score: {second:.2f}. Try again or request a manual review."
        )
    return (
        f"NO MATCH: The image passed the quality checks, but no stored profile "
        f"met the matching rules. Best score: {score:.2f}."
    )
