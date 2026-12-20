from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class QualityReport:
    usable: bool
    issues: list[str]
    details: dict[str, float | str]


def assess_face_quality(
    frame: np.ndarray,
    face,
    *,
    min_face_ratio: float = 0.04,
    min_sharpness: float = 45.0,
    min_brightness: float = 55.0,
    max_brightness: float = 205.0,
    max_eye_tilt_degrees: float = 20.0,
) -> QualityReport:
    """
    Assess one InsightFace detection.

    `face` is an InsightFace face object with `bbox` and, when available,
    `kps` (five facial landmarks).
    """
    if frame is None or frame.size == 0:
        return QualityReport(False, ["No camera image was received."], {})

    height, width = frame.shape[:2]
    x1, y1, x2, y2 = np.rint(face.bbox).astype(int)

    # Clip the box for cropping, while remembering whether it touched the edge.
    clipped_x1 = max(0, x1)
    clipped_y1 = max(0, y1)
    clipped_x2 = min(width, x2)
    clipped_y2 = min(height, y2)

    issues = []
    details = {}

    if x1 <= 0 or y1 <= 0 or x2 >= width or y2 >= height:
        issues.append("Part of the face may be outside the camera frame.")

    face_width = max(0, clipped_x2 - clipped_x1)
    face_height = max(0, clipped_y2 - clipped_y1)

    if face_width == 0 or face_height == 0:
        return QualityReport(
            False,
            issues + ["The face region is incomplete or could not be measured."],
            details,
        )

    face_ratio = (face_width * face_height) / float(width * height)
    details["face_frame_percent"] = round(face_ratio * 100, 1)

    if face_ratio < min_face_ratio:
        issues.append("The face is too small in the image. Move closer to the camera.")

    face_crop = frame[clipped_y1:clipped_y2, clipped_x1:clipped_x2]
    gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)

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

    # InsightFace's five landmarks are usually left eye, right eye, nose,
    # left mouth corner, right mouth corner.
    keypoints = getattr(face, "kps", None)
    if keypoints is not None and len(keypoints) >= 2:
        left_eye = np.asarray(keypoints[0], dtype=float)
        right_eye = np.asarray(keypoints[1], dtype=float)
        dx = right_eye[0] - left_eye[0]
        dy = right_eye[1] - left_eye[1]
        eye_tilt = abs(float(np.degrees(np.arctan2(dy, dx))))
        details["eye_tilt_degrees"] = round(eye_tilt, 1)

        if eye_tilt > max_eye_tilt_degrees:
            issues.append("The face is tilted. Keep your eyes level with the camera.")

    return QualityReport(
        usable=(len(issues) == 0),
        issues=issues,
        details=details,
    )


def explain_result(quality: QualityReport, match_result=None) -> str:
    """Return a plain-language explanation for the display."""
    if not quality.usable:
        return "RETAKE IMAGE: " + " ".join(quality.issues)

    if match_result is None:
        return "Image quality is acceptable. Ready to compare the face."

    decision = match_result.decision.upper()
    score = match_result.best_score
    second = match_result.second_score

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

