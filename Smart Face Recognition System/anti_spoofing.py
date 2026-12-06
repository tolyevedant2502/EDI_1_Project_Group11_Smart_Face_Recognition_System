import tkinter as tk
from tkinter import messagebox

import cv2
from deepface import DeepFace

WINDOW_NAME = "Face Anti-Spoofing"

def create_face_detector():
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    if cascade.empty():
        raise RuntimeError("The OpenCV Haar face-cascade file could not be loaded.")
    return cascade, "cascade"


def detect_faces(detector, detector_type, frame):
    del detector_type
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(30, 30),
    )
    return [tuple(int(value) for value in face) for face in faces]

def webcam_consent() -> bool:
    try:
        root = tk.Tk()
        root.withdraw()
        allowed = messagebox.askyesno(
            "Webcam Consent",
            "This program needs webcam access for face anti-spoofing.\n\n"
            "Do you allow webcam access?",
            parent=root,
        )
        root.destroy()
        return allowed
    except tk.TclError:
        return False


def gui_available() -> bool:
    try:
        cv2.namedWindow(WINDOW_NAME)
        cv2.destroyWindow(WINDOW_NAME)
        return True
    except cv2.error:
        return False


def draw_text(frame, text, y, color=(255, 255, 255)) -> None:
    cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, color, 2, cv2.LINE_AA)


def extract_faces_for_verification(frame, detector, detector_type, spoofing_model):
    """Run FasNet on the original frame and the detector's face rectangle."""

    detected_faces = detect_faces(detector, detector_type, frame)
    if len(detected_faces) != 1:
        return None

    x, y, width, height = detected_faces[0]
    frame_height, frame_width = frame.shape[:2]
    x = max(0, min(x, frame_width - 1))
    y = max(0, min(y, frame_height - 1))
    width = min(width, frame_width - x)
    height = min(height, frame_height - y)
    if width <= 0 or height <= 0:
        return None

    is_real, score = spoofing_model.analyze(
        img=frame,
        facial_area=(x, y, width, height),
    )
    return [{"is_real": bool(is_real), "antispoof_score": float(score)}]


def main() -> None:
    if not webcam_consent():
        return

    if not gui_available():
        print("OpenCV GUI is unavailable. Install GUI-enabled OpenCV.")
        return

    status = "Press S to check | Q to quit"
    camera = None

    try:
        detector, detector_type = create_face_detector()
        spoofing_model = DeepFace.build_model("Fasnet", task="spoofing")
        camera = cv2.VideoCapture(0)
        if not camera.isOpened():
            camera.release()
            print("Unable to access the webcam.")
            return

        while True:
            ret, frame = camera.read()
            if not ret:
                status = "Unable to read webcam frame"
                break

            draw_text(frame, status, 35)
            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            if key != ord("s"):
                continue

            try:
                faces = extract_faces_for_verification(
                    frame, detector, detector_type, spoofing_model
                )

                if faces is None:
                    status = "Show exactly one face"
                    continue

                if len(faces) != 1:
                    status = "Show exactly one face"
                    continue

                result = faces[0]
                if result.get("is_real") is True:
                    status = "LIVE FACE DETECTED - PASSED"
                    color = (0, 255, 0)
                elif result.get("is_real") is False:
                    status = "SPOOF DETECTED - FAILED"
                    color = (0, 0, 255)
                else:
                    status = "Unable to determine face status"
                    color = (0, 165, 255)

                score = result.get("antispoof_score")
                if score is not None:
                    status += f" | Score: {score:.3f}"
                draw_text(frame, status, 35, color)
                cv2.imshow(WINDOW_NAME, frame)
                cv2.waitKey(800)
            except Exception as error:
                status = f"Verification error: {str(error)[:70]}"
    finally:
        if camera is not None:
            camera.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass


if __name__ == "__main__":
    main()
