import cv2
import face_recognition
import os
import pickle
from datetime import datetime
import numpy as np

# Paths
DATA_DIR = "employees"
MODEL_FILE = "encodings.pkl"
ATTENDANCE_FILE = "attendance.csv"

os.makedirs(DATA_DIR, exist_ok=True)

# Load or initialize encodings
if os.path.exists(MODEL_FILE):
    with open(MODEL_FILE, "rb") as f:
        known_encodings, known_names = pickle.load(f)
    # Sanitize known_encodings: only keep valid 128-dim vectors
    temp_encodings, temp_names = [], []
    for enc, name in zip(known_encodings, known_names):
        enc = np.array(enc)
        if enc.shape == (128,):
            temp_encodings.append(enc)
            temp_names.append(name)
    known_encodings, known_names = temp_encodings, temp_names
else:
    known_encodings, known_names = [], []

def save_model():
    with open(MODEL_FILE, "wb") as f:
        pickle.dump((known_encodings, known_names), f)

def capture_face(name):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot access webcam.")
        return

    print("Capturing face... Press 'q' to capture.")

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        cv2.imshow("Capture Face", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            boxes = face_recognition.face_locations(rgb_frame)
            if len(boxes) == 0:
                print("No face detected. Try again.")
                continue

            encoding = face_recognition.face_encodings(rgb_frame, boxes)[0]
            known_encodings.append(encoding)
            known_names.append(name)
            save_model()
            print(f"Face registered successfully for {name} ✅")
            break

    cap.release()
    cv2.destroyAllWindows()

def take_attendance():
    if len(known_encodings) == 0:
        print("No registered faces. Register first.")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot access webcam.")
        return

    marked_today = set()  # Track logged names in this session
    recognized = False    # For optional single-recognition exit
    print("Looking for faces... Press 'q' to exit.")

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        # Resize for faster processing
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        # Detect faces
        boxes = face_recognition.face_locations(rgb_small)
        encodings = face_recognition.face_encodings(rgb_small, boxes)

        for i, encoding in enumerate(encodings):
            matches = face_recognition.compare_faces(known_encodings, encoding)
            if True in matches:
                matched_name = known_names[matches.index(True)]

                # Log attendance only once per session
                if matched_name not in marked_today:
                    print(f"Attendance successful for {matched_name} ✅")
                    with open(ATTENDANCE_FILE, "a") as f:
                        f.write(f"{matched_name},{datetime.now()}\n")
                    marked_today.add(matched_name)
                    recognized = True  # can be used to break the loop if needed

                # Draw rectangle on full-size frame
                top, right, bottom, left = boxes[i]
                top *= 4
                right *= 4
                bottom *= 4
                left *= 4
                cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                cv2.putText(frame, f"{matched_name} ✅", (left, top - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Attendance", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):  # always active
            break

        # if cv2.waitKey(1) & 0xFF == ord('q') or recognized:  # once active
        #     break

    cap.release()
    cv2.destroyAllWindows()
    print("Attendance session ended.")


def main():
    while True:
        print("\n=== Employee System ===")
        print("1. Register Employee")
        print("2. Take Attendance")
        print("3. Exit")

        choice = input("Enter choice: ").strip()
        if choice == "1":
            name = input("Enter employee name: ").strip()
            if name:
                capture_face(name)
            else:
                print("Name cannot be empty.")
        elif choice == "2":
            take_attendance()
        elif choice == "3":
            print("Exiting...")
            break
        else:
            print("Invalid choice.")

if __name__ == "__main__":
    main()
