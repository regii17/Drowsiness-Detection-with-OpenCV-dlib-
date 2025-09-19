import cv2
import dlib
import numpy as np
from scipy.spatial import distance as dist
from gtts import gTTS
import os
import threading
from playsound import playsound
import time

# Hitung Eye Aspect Ratio (EAR)
def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

# Fungsi alarm suara loop
def alarm_loop():
    global ALERT_ON
    while ALERT_ON:
        tts = gTTS("Kamu mengantuk, harap waspada!", lang="id")
        filename = "alert.mp3"
        tts.save(filename)
        playsound(filename)
        os.remove(filename)
        time.sleep(1)  # jeda biar nggak terlalu rapat

# Load detektor wajah dan landmarks
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

# Indeks untuk mata kiri dan kanan (sesuai 68 landmarks)
(lStart, lEnd) = (42, 48)  # kanan
(rStart, rEnd) = (36, 42)  # kiri

# Parameter deteksi mengantuk
EAR_THRESH = 0.25   # ambang batas mata tertutup
EAR_CONSEC_FRAMES = 30  # berapa frame berturut-turut dianggap mengantuk

counter = 0
ALERT_ON = False

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray, 0)

    for face in faces:
        shape = predictor(gray, face)
        shape_np = np.zeros((68, 2), dtype="int")
        
        for i in range(68):
            shape_np[i] = (shape.part(i).x, shape.part(i).y)

        leftEye = shape_np[lStart:lEnd]
        rightEye = shape_np[rStart:rEnd]
        
        leftEAR = eye_aspect_ratio(leftEye)
        rightEAR = eye_aspect_ratio(rightEye)
        ear = (leftEAR + rightEAR) / 2.0

        # Gambar area mata
        cv2.polylines(frame, [leftEye], True, (0,255,0), 1)
        cv2.polylines(frame, [rightEye], True, (0,255,0), 1)

        if ear < EAR_THRESH:
            counter += 1
            if counter >= EAR_CONSEC_FRAMES:
                if not ALERT_ON:
                    ALERT_ON = True
                    # Jalankan alarm di thread
                    threading.Thread(target=alarm_loop, daemon=True).start()
                cv2.putText(frame, "MENGANTUK!", (50,100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,0,255), 3)
        else:
            counter = 0
            ALERT_ON = False  # otomatis hentikan loop alarm

        cv2.putText(frame, f"EAR: {ear:.2f}", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    cv2.imshow("Deteksi Mengantuk", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
