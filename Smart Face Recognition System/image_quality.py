try:
    import tkinter as tk
    from tkinter import messagebox
except ImportError:
    tk = messagebox = None

import cv2

WINDOW_NAME = "Smart Image Quality Assessment"

def ask_webcam_consent() -> bool:
    if tk is None:
        return False
    root = None
    try:
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        return bool(
            messagebox.askyesno(
                "Webcam consent",
                "This program needs access to your camera for live face detection.\n\n"
                "Do you allow camera access?",
                parent=root,
            )
        )
    except tk.TclError as error:
        print(f"Unable to show the consent dialog: {error}")
        return False
    finally:
        if root is not None:
            root.destroy()


def gui_available() -> bool:
    if not all(hasattr(cv2, name) for name in ("namedWindow", "destroyWindow")):
        return False
    try:
        cv2.namedWindow(WINDOW_NAME)
        cv2.destroyWindow(WINDOW_NAME)
        return True
    except cv2.error:
        return False


def open_camera(camera_index: int = 0):
    if not hasattr(cv2, "VideoCapture"):
        raise RuntimeError("This OpenCV build does not provide VideoCapture.")

    camera = cv2.VideoCapture(camera_index)
    if camera.isOpened():
        return camera

    camera.release()
    directshow = getattr(cv2, "CAP_DSHOW", None)
    if directshow is not None:
        camera = cv2.VideoCapture(camera_index, directshow)
        if camera.isOpened():
            return camera

    camera.release()
    raise RuntimeError("Unable to access the webcam.")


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


def close_camera(camera) -> None:
    if camera is not None:
        camera.release()
    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass

def put_text(frame, text, position, color, scale=0.7) -> None:
    cv2.putText(
        frame,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        2,
        cv2.LINE_AA,
    )

def main() -> None:
    if not ask_webcam_consent():
        print("Camera access was not granted. Exiting.")
        return

    if not gui_available():
        print("OpenCV GUI is unavailable. Install GUI-enabled opencv-python.")
        return

    camera = None
    try:
        detector, detector_type = create_face_detector()
        camera = open_camera()
        print("Camera started. Press Q to quit.")

        while True:
            ret, frame = camera.read()
            if not ret:
                print("Unable to read a frame from the webcam.")
                break

            faces = detect_faces(detector, detector_type, frame)
            if not faces:
                put_text(frame, "No face detected", (20, 40), (0, 0, 255))
            elif len(faces) > 1:
                put_text(frame, "Please show one face", (20, 40), (0, 165, 255))
            else:
                x, y, w, h = faces[0]
                height, width = frame.shape[:2]
                x = max(0, min(x, width - 1))
                y = max(0, min(y, height - 1))
                w = min(w, width - x)
                h = min(h, height - y)

                if w <= 0 or h <= 0:
                    put_text(frame, "Invalid face region", (20, 40), (0, 0, 255))
                else:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    face_gray = gray[y:y + h, x:x + w]

                    sharpness = float(cv2.Laplacian(face_gray, cv2.CV_64F).var())
                    brightness = float(face_gray.mean())
                    frame_area = max(height * width, 1)
                    face_ratio = (w * h) / frame_area

                    problems = []
                    if sharpness < 75:
                        problems.append("Blurry image")
                    if brightness < 60:
                        problems.append("Too dark")
                    elif brightness > 200:
                        problems.append("Too bright")
                    if face_ratio < 0.02:
                        problems.append("Face too small")

                    if problems:
                        status = "RECAPTURE"
                        color = (0, 0, 255)
                        message = ", ".join(problems)
                    else:
                        status = "QUALITY GOOD"
                        color = (0, 255, 0)
                        message = "Image suitable for testing"

                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                    put_text(frame, status, (20, 35), color)
                    put_text(frame, message, (20, 70), color, 0.55)
                    put_text(
                        frame,
                        f"Sharpness: {sharpness:.1f}",
                        (20, 110),
                        (255, 255, 255),
                        0.55,
                    )
                    put_text(
                        frame,
                        f"Brightness: {brightness:.1f}",
                        (20, 140),
                        (255, 255, 255),
                        0.55,
                    )

            cv2.imshow(WINDOW_NAME, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except (RuntimeError, cv2.error) as error:
        print(f"Image-quality assessment stopped: {error}")
    finally:
        close_camera(camera)


if __name__ == "__main__":
    main()

def assess(frame, bbox, face=None):
    """Browser-compatible quality assessment using the existing XAI checks."""
    from types import SimpleNamespace
    from explanable_ai import assess_face_quality
    x, y, w, h = map(int, bbox)
    candidate = face if face is not None else SimpleNamespace(bbox=(x,y,x+w,y+h))
    report = assess_face_quality(frame, candidate)
    x1, y1, x2, y2 = map(int, candidate.bbox)
    gray = cv2.cvtColor(frame[max(0,y1):max(0,y2),max(0,x1):max(0,x2)], cv2.COLOR_BGR2GRAY) if x2>x1 and y2>y1 and frame[max(0,y1):max(0,y2),max(0,x1):max(0,x2)].size else None
    if gray is not None and gray.size:
        import numpy as np
        report.details["contrast"] = round(float(gray.std()), 2)
        report.details["noise_proxy"] = round(float(np.abs(gray.astype(float)-cv2.medianBlur(gray,3).astype(float)).mean()), 2)
    return report
