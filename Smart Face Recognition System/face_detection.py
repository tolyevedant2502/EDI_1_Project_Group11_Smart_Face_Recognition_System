try:
    import tkinter as tk
    from tkinter import messagebox
except ImportError:
    tk = messagebox = None

import cv2

WINDOW_NAME = "Smart Face Camera"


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
    if frame is None or not hasattr(frame, "shape") or frame.size == 0:
        raise ValueError("A non-empty camera frame is required for face detection.")
    if frame.ndim != 3 or frame.shape[2] not in (3, 4):
        raise ValueError("Face detection expects a BGR or BGRA image.")
    if frame.shape[2] == 4:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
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
            for x, y, w, h in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    "Face detected",
                    (x, max(y - 10, 25)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

            cv2.imshow(WINDOW_NAME, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except (RuntimeError, cv2.error) as error:
        print(f"Face detection stopped: {error}")
    finally:
        close_camera(camera)


if __name__ == "__main__":
    main()
