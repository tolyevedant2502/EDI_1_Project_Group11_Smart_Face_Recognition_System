import cv2

# Open webcam
camera = cv2.VideoCapture(0)

# Load face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

while True:
    ret, frame = camera.read()

    if not ret:
        print("Unable to access webcam")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.3, minNeighbors=5
    )

    if len(faces) == 0:
        cv2.putText(
            frame, "No face detected",
            (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 0, 255), 2
        )

    elif len(faces) > 1:
        cv2.putText(
            frame, "Please show one face",
            (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 165, 255), 2
        )

    else:
        x, y, w, h = faces[0]

        face_gray = gray[y:y+h, x:x+w]

        # 1. Check image sharpness
        sharpness = cv2.Laplacian(
            face_gray, cv2.CV_64F
        ).var()

        # 2. Check brightness
        brightness = face_gray.mean()

        # 3. Check face size
        frame_area = frame.shape[0] * frame.shape[1]
        face_ratio = (w * h) / frame_area

        problems = []

        # Initial experimental thresholds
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

        # Display face rectangle
        cv2.rectangle(
            frame, (x, y), (x+w, y+h), color, 2
        )

        cv2.putText(
            frame, status, (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, color, 2
        )

        cv2.putText(
            frame, message, (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55, color, 2
        )

        cv2.putText(
            frame, f"Sharpness: {sharpness:.1f}",
            (20, 110), cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (255, 255, 255), 2
        )

        cv2.putText(
            frame, f"Brightness: {brightness:.1f}",
            (20, 140), cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (255, 255, 255), 2
        )

    cv2.imshow("Smart Image Quality Assessment", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()
