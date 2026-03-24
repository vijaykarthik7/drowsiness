import cv2
import mediapipe as mp
import numpy as np
import time
import winsound
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
import time
import winsound
from collections import deque

# ---------------- SETTINGS ----------------
EAR_THRESHOLD = 0.23
EYE_CLOSE_TIME = 2.0

MAR_THRESHOLD = 0.6
YAWN_DURATION = 1.8

PERCLOS_WINDOW = 120  # frames (~4 sec)
FATIGUE_ALERT_SCORE = 70

RIGHT_EYE = [33,160,158,133,153,144]
LEFT_EYE  = [362,385,387,263,373,380]

# ---------------- SOUND ----------------
def alarm():
    try:
        winsound.Beep(1000, 300)
    except:
        pass

# ---------------- CALCULATIONS ----------------
def dist(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

def EAR(eye):
    v1 = dist(eye[1], eye[5])
    v2 = dist(eye[2], eye[4])
    h = dist(eye[0], eye[3])
    return (v1 + v2)/(2*h) if h != 0 else 0

def MAR(lm, w, h):
    left  = np.array([lm[61].x*w, lm[61].y*h])
    right = np.array([lm[291].x*w, lm[291].y*h])
    top   = np.array([lm[13].x*w, lm[13].y*h])
    bot   = np.array([lm[14].x*w, lm[14].y*h])
    width = np.linalg.norm(left-right)
    height = np.linalg.norm(top-bot)
    return height/width if width != 0 else 0

# ---------------- MAIN ----------------
def main():
    mp_face = mp.solutions.face_mesh
    mesh = mp_face.FaceMesh(max_num_faces=1, refine_landmarks=True)

    cap = cv2.VideoCapture(0)

    # STATE
    eye_start = None
    yawn_start = None
    yawn_active = False
    last_alarm = 0

    closed_frames = deque(maxlen=PERCLOS_WINDOW)
    nose_y_hist = deque(maxlen=20)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = mesh.process(rgb)

        ear = 0
        mar = 0
        fatigue_score = 0

        if res.multi_face_landmarks:
            lm = res.multi_face_landmarks[0].landmark

            # -------- EYES --------
            r_eye = [(int(lm[i].x*w), int(lm[i].y*h)) for i in RIGHT_EYE]
            l_eye = [(int(lm[i].x*w), int(lm[i].y*h)) for i in LEFT_EYE]
            ear = min(EAR(r_eye), EAR(l_eye))

            if ear < EAR_THRESHOLD:
                closed_frames.append(1)
                if eye_start is None:
                    eye_start = time.time()
            else:
                closed_frames.append(0)
                eye_start = None

            # -------- PERCLOS --------
            perclos = sum(closed_frames)/len(closed_frames) if closed_frames else 0

            # -------- YAWN --------
            mar = MAR(lm, w, h)
            now = time.time()

            if mar > MAR_THRESHOLD:
                if yawn_start is None:
                    yawn_start = now
                if now - yawn_start > YAWN_DURATION and not yawn_active:
                    fatigue_score += 30
                    yawn_active = True
            else:
                yawn_start = None
                yawn_active = False

            # -------- HEAD NOD --------
            nose_y = int(lm[1].y * h)
            nose_y_hist.append(nose_y)

            if len(nose_y_hist) > 10:
                movement = max(nose_y_hist) - min(nose_y_hist)
                if movement > 20:
                    fatigue_score += 20
                    nose_y_hist.clear()

            # -------- SCORE BUILD --------
            fatigue_score += perclos * 100

            if eye_start and (now - eye_start > EYE_CLOSE_TIME):
                fatigue_score += 50

            fatigue_score = min(fatigue_score, 100)

        # -------- ALERT --------
        if fatigue_score > FATIGUE_ALERT_SCORE:
            label = "DROWSY ALERT"
            color = (0,0,255)

            if time.time() - last_alarm > 1:
                alarm()
                last_alarm = time.time()
        else:
            label = "Normal"
            color = (0,255,0)

        # -------- DISPLAY --------
        cv2.putText(frame, label, (20,40),
                    cv2.FONT_HERSHEY_SIMPLEX,1,color,2)

        cv2.putText(frame, f"Score: {int(fatigue_score)}", (20,80),
                    cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,255,255),2)

        cv2.putText(frame, f"EAR: {ear:.2f}", (20,120),
                    cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)

        cv2.putText(frame, f"MAR: {mar:.2f}", (20,150),
                    cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)

        cv2.imshow("PRO Fatigue Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    mesh.close()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

# ---------------- SETTINGS ----------------
EAR_THRESHOLD = 0.23
EYE_CLOSE_TIME = 2.0

MAR_THRESHOLD = 0.6
YAWN_DURATION = 1.8

PERCLOS_WINDOW = 120  # frames (~4 sec)
FATIGUE_ALERT_SCORE = 70

RIGHT_EYE = [33,160,158,133,153,144]
LEFT_EYE  = [362,385,387,263,373,380]

# ---------------- SOUND ----------------
def alarm():
    try:
        winsound.Beep(1000, 300)
    except:
        pass

# ---------------- CALCULATIONS ----------------
def dist(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

def EAR(eye):
    v1 = dist(eye[1], eye[5])
    v2 = dist(eye[2], eye[4])
    h = dist(eye[0], eye[3])
    return (v1 + v2)/(2*h) if h != 0 else 0

def MAR(lm, w, h):
    left  = np.array([lm[61].x*w, lm[61].y*h])
    right = np.array([lm[291].x*w, lm[291].y*h])
    top   = np.array([lm[13].x*w, lm[13].y*h])
    bot   = np.array([lm[14].x*w, lm[14].y*h])
    width = np.linalg.norm(left-right)
    height = np.linalg.norm(top-bot)
    return height/width if width != 0 else 0

# ---------------- MAIN ----------------
def main():
    mp_face = mp.solutions.face_mesh
    mesh = mp_face.FaceMesh(max_num_faces=1, refine_landmarks=True)

    cap = cv2.VideoCapture(0)

    # STATE
    eye_start = None
    yawn_start = None
    yawn_active = False
    last_alarm = 0

    closed_frames = deque(maxlen=PERCLOS_WINDOW)
    nose_y_hist = deque(maxlen=20)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = mesh.process(rgb)

        ear = 0
        mar = 0
        fatigue_score = 0

        if res.multi_face_landmarks:
            lm = res.multi_face_landmarks[0].landmark

            # -------- EYES --------
            r_eye = [(int(lm[i].x*w), int(lm[i].y*h)) for i in RIGHT_EYE]
            l_eye = [(int(lm[i].x*w), int(lm[i].y*h)) for i in LEFT_EYE]
            ear = min(EAR(r_eye), EAR(l_eye))

            if ear < EAR_THRESHOLD:
                closed_frames.append(1)
                if eye_start is None:
                    eye_start = time.time()
            else:
                closed_frames.append(0)
                eye_start = None

            # -------- PERCLOS --------
            perclos = sum(closed_frames)/len(closed_frames) if closed_frames else 0

            # -------- YAWN --------
            mar = MAR(lm, w, h)
            now = time.time()

            if mar > MAR_THRESHOLD:
                if yawn_start is None:
                    yawn_start = now
                if now - yawn_start > YAWN_DURATION and not yawn_active:
                    fatigue_score += 30
                    yawn_active = True
            else:
                yawn_start = None
                yawn_active = False

            # -------- HEAD NOD --------
            nose_y = int(lm[1].y * h)
            nose_y_hist.append(nose_y)

            if len(nose_y_hist) > 10:
                movement = max(nose_y_hist) - min(nose_y_hist)
                if movement > 20:
                    fatigue_score += 20
                    nose_y_hist.clear()

            # -------- SCORE BUILD --------
            fatigue_score += perclos * 100

            if eye_start and (now - eye_start > EYE_CLOSE_TIME):
                fatigue_score += 50

            fatigue_score = min(fatigue_score, 100)

        # -------- ALERT --------
        if fatigue_score > FATIGUE_ALERT_SCORE:
            label = "DROWSY ALERT"
            color = (0,0,255)

            if time.time() - last_alarm > 1:
                alarm()
                last_alarm = time.time()
        else:
            label = "Normal"
            color = (0,255,0)

        # -------- DISPLAY --------
        cv2.putText(frame, label, (20,40),
                    cv2.FONT_HERSHEY_SIMPLEX,1,color,2)

        cv2.putText(frame, f"Score: {int(fatigue_score)}", (20,80),
                    cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,255,255),2)

        cv2.putText(frame, f"EAR: {ear:.2f}", (20,120),
                    cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)

        cv2.putText(frame, f"MAR: {mar:.2f}", (20,150),
                    cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)

        cv2.imshow("PRO Fatigue Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    mesh.close()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()