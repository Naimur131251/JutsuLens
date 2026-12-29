"""
JutsuLens - Phase 4: Body Mask
============================================
Webcam (ba DroidCam) theke video niye MediaPipe diye
dui haater 21 kore point (landmark) track kore screen e dekhay.

MediaPipe er notun Tasks API (HandLandmarker) use kora hoyeche,
tai Python 3.9 - 3.14 sob version ei cholbe.
Prothombar hand_landmarker.task model file ta Google theke
auto-download hobe (internet lagbe, ekbar matro).

Keys:
    Q / Esc  - bondho
    C        - porer camera te jao (camera index bodlao)
    S        - screenshot save (screenshots folder e)
    F        - mirror flip on/off
"""

import math
import os
import sys
import time
import urllib.request

# --- Library check: na thakle bujhiye bole bondho hobe ---
try:
    import cv2
    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
except ImportError as e:
    print("Library paoa jay ni:", e)
    print()
    print("Age install koro (jutsulens folder e terminal khule):")
    print("    py -m pip install -r requirements.txt")
    print()
    print("Tomar Python version:", sys.version.split()[0])
    sys.exit(1)

# Haater haddi / line gulo - kon point er sathe kon point jora
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),            # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),            # index
    (5, 9), (9, 10), (10, 11), (11, 12),       # middle
    (9, 13), (13, 14), (14, 15), (15, 16),     # ring
    (13, 17), (17, 18), (18, 19), (19, 20),    # pinky
    (0, 17),                                    # palm
]

# Anguler mathar point gulo (thumb, index, middle, ring, pinky)
FINGERTIPS = [4, 8, 12, 16, 20]

WINDOW = "JutsuLens - Phase 4: Body Mask"

# Sign er talika: (thumb, index, middle, ring, pinky) - 1 = angul utha, 0 = bhanga
SIGNS = {
    (1, 1, 1, 1, 1): "Open Palm",
    (0, 0, 0, 0, 0): "Fist",
    (0, 1, 1, 0, 0): "Peace",
    (0, 1, 0, 0, 0): "Point",
    (1, 0, 0, 0, 0): "Thumbs Up",
    (0, 1, 0, 0, 1): "Rock",
    (0, 1, 1, 1, 0): "Three",
    (0, 1, 1, 1, 1): "Four",
}

HOLD_SECONDS = 0.8   # sign ta etokkhon dhore rakhle trigger hobe


def _dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def fingers_up(landmarks):
    """Kon kon angul utha ache ber kore: [thumb, index, middle, ring, pinky].

    Haat ulta-palta jekono dike thakleo kaj korbe, karon upor-nich na dekhe
    kobji theke durotto dekha hoy: angul soja thakle matha kobji theke dure,
    bhanga thakle kache.
    """
    wrist = landmarks[0]
    up = []
    # Thumb: matha pinky-r gorar (17) theke dure thakle utha
    up.append(1 if _dist(landmarks[4], landmarks[17]) >
              _dist(landmarks[3], landmarks[17]) else 0)
    # Baki 4 angul: matha (tip) majher joint (pip) er cheye kobji theke dure kina
    for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        up.append(1 if _dist(landmarks[tip], wrist) >
                  _dist(landmarks[pip], wrist) else 0)
    return up


def recognize_sign(landmarks):
    """Haater sign er nam dey, na mille None. Sathe anguler obosthao dey."""
    up = fingers_up(landmarks)
    # OK sign alada: thumb ar index er matha kachakachi, baki 3 angul utha
    palm_size = _dist(landmarks[0], landmarks[9]) or 0.001
    if up[2:] == [1, 1, 1] and _dist(landmarks[4], landmarks[8]) < palm_size * 0.45:
        return "OK", up
    return SIGNS.get(tuple(up)), up

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HAND_MODEL = os.path.join(BASE_DIR, "hand_landmarker.task")
HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
                  "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
FACE_MODEL = os.path.join(BASE_DIR, "face_landmarker.task")
FACE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
                  "face_landmarker/face_landmarker/float16/1/face_landmarker.task")
SEG_MODEL = os.path.join(BASE_DIR, "selfie_segmenter.tflite")
SEG_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
                 "image_segmenter/selfie_segmenter/float16/1/selfie_segmenter.tflite")

BG_MODES = ["Off", "Blur", "Invisible"]


def apply_background(frame, person_mask, mode, empty_room):
    """Shorirer mask diye background blur kore ba shorir gayeb kore dey."""
    h, w = frame.shape[:2]
    mask = cv2.resize(person_mask, (w, h))
    mask = cv2.GaussianBlur(mask, (7, 7), 0)          # kinara norom
    alpha = np.clip(mask, 0.0, 1.0)[:, :, None]       # 1 = manush, 0 = background
    if mode == "Blur":
        bg = cv2.GaussianBlur(frame, (55, 55), 0)
    elif mode == "Invisible" and empty_room is not None:
        bg = empty_room
    else:
        return frame
    out = frame.astype(np.float32) * alpha + bg.astype(np.float32) * (1 - alpha)
    return out.astype(np.uint8)


def ensure_model(path, url, name):
    """Model file na thakle Google theke download kore (ekbar matro)."""
    if os.path.exists(path) and os.path.getsize(path) > 100000:
        return True
    print(f"Prothombar {name} model download hocche (internet lagbe)...")
    try:
        urllib.request.urlretrieve(url, path)
    except Exception as e:
        print("Model download holo na:", e)
        print("Internet connection check kore abar start.bat chalao.")
        return False
    print("Model download sesh!")
    return True


def draw_sharingan(frame, center, radius, angle):
    """Ekta chokhe laal Sharingan ake: laal gol, kaalo ring, 3 tomoe ghure."""
    cx, cy = center
    # Halka laal glow
    glow = frame.copy()
    cv2.circle(glow, center, int(radius * 1.7), (0, 0, 180), cv2.FILLED)
    cv2.addWeighted(glow, 0.25, frame, 0.75, 0, frame)
    # Laal iris + kaalo ring + majhe pupil
    cv2.circle(frame, center, radius, (0, 0, 220), cv2.FILLED)
    cv2.circle(frame, center, radius, (0, 0, 0), max(1, radius // 8))
    cv2.circle(frame, center, max(2, radius // 3), (0, 0, 0), cv2.FILLED)
    # 3 tomoe - chhoto kaalo gol + lej, aste aste ghure
    for i in range(3):
        a = angle + i * (2 * math.pi / 3)
        tx = int(cx + radius * 0.62 * math.cos(a))
        ty = int(cy + radius * 0.62 * math.sin(a))
        cv2.circle(frame, (tx, ty), max(2, radius // 4), (0, 0, 0), cv2.FILLED)
        tail_a = a + 0.9
        ex = int(cx + radius * 0.85 * math.cos(tail_a))
        ey = int(cy + radius * 0.85 * math.sin(tail_a))
        cv2.line(frame, (tx, ty), (ex, ey), (0, 0, 0), max(1, radius // 6))


def draw_eyes(frame, landmarks, angle):
    """Dui chokher iris er jaygay Sharingan bosay."""
    h, w = frame.shape[:2]
    # (iris center, chokher ek kona, onno kona)
    for iris, corner_a, corner_b in [(468, 33, 133), (473, 362, 263)]:
        if len(landmarks) <= iris:
            return
        c = landmarks[iris]
        eye_w = _dist(landmarks[corner_a], landmarks[corner_b]) * w
        radius = max(4, int(eye_w * 0.26))
        draw_sharingan(frame, (int(c.x * w), int(c.y * h)), radius, angle)


def open_camera(index):
    """Windows e DirectShow diye camera khulle taratari khole."""
    if sys.platform.startswith("win"):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(index)

    if not cap.isOpened():
        cap.release()
        return None

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    # Frame ashe kina check - na ashle ei index e camera nei
    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        return None
    return cap


def find_camera(start=0):
    """start theke 0..3 index try kore prothom kajer camera ta dey."""
    for i in range(start, start + 4):
        index = i % 4
        cap = open_camera(index)
        if cap is not None:
            return cap, index
    return None, -1


def draw_hand(frame, landmarks, label):
    """Ekta haater line, sobuj dot ar anguler mathay boro dot ake."""
    h, w = frame.shape[:2]
    points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

    # Haater haddi / line gulo
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, points[a], points[b], (255, 255, 255), 2, cv2.LINE_AA)

    # Sob point e sobuj dot
    for x, y in points:
        cv2.circle(frame, (x, y), 4, (0, 255, 0), cv2.FILLED)

    # Anguler matha gulo boro holud dot diye alada kore dekhano
    for tip in FINGERTIPS:
        cx, cy = points[tip]
        cv2.circle(frame, (cx, cy), 8, (0, 255, 255), cv2.FILLED)
        cv2.circle(frame, (cx, cy), 8, (0, 0, 0), 2)

    # Kobji (wrist) er kache Left / Right label
    wx, wy = points[0]
    cv2.putText(
        frame, label, (wx - 20, wy + 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA,
    )


def draw_hud(frame, fps, hand_count, camera_index):
    """Uporer kalo bar e FPS, haater songkhya ar key gulo dekhay."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 64), (0, 0, 0), cv2.FILLED)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    cv2.putText(
        frame,
        f"FPS: {fps:.0f}   Hands: {hand_count}   Camera: {camera_index}",
        (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA,
    )
    cv2.putText(
        frame, "Q: Quit   C: Next Camera   S: Screenshot   F: Flip",
        (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA,
    )


def main():
    print("JutsuLens - Phase 4: Body Mask")

    if not ensure_model(HAND_MODEL, HAND_MODEL_URL, "hand"):
        return
    if not ensure_model(FACE_MODEL, FACE_MODEL_URL, "face"):
        return
    if not ensure_model(SEG_MODEL, SEG_MODEL_URL, "body mask"):
        return

    print("Camera khujchi... (webcam lagano rekho, OBS bondho rekho)")
    cap, camera_index = find_camera(0)
    if cap is None:
        print()
        print("Kono camera paoa gelo na!")
        print("Check koro:")
        print("  1. Webcam PC te lagano ache kina")
        print("  2. DroidCam use korle phone app + PC client connect hoyeche kina")
        print("  3. OBS ba onno app camera dhore rekheche kina - thakle bondho koro")
        return

    print(f"Camera paoa geche: index {camera_index}")
    print("Window khulche... bondho korte Q chapbe.")

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=HAND_MODEL,
            delegate=mp_python.BaseOptions.Delegate.CPU,  # GPU nei, CPU tei cholbe
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)

    face_options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=FACE_MODEL,
            delegate=mp_python.BaseOptions.Delegate.CPU,
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    face_landmarker = vision.FaceLandmarker.create_from_options(face_options)

    seg_options = vision.ImageSegmenterOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=SEG_MODEL,
            delegate=mp_python.BaseOptions.Delegate.CPU,
        ),
        running_mode=vision.RunningMode.VIDEO,
        output_category_mask=False,
        output_confidence_masks=True,
    )
    segmenter = vision.ImageSegmenter.create_from_options(seg_options)

    mirror = True
    eyes_on = True          # Sharingan chokh on/off (E key)
    bg_mode = 0             # BG_MODES er index (B key te bodlay)
    empty_room = None       # khali room er chhobi (R key te capture)
    last_raw = None         # sesh raw frame, capture er jonno
    fps = 0.0
    prev_time = time.time()
    start_time = time.time()
    shot_count = 0
    held_sign = None        # ekhn je sign dhore rakha hoyeche
    held_since = 0.0        # kokhon theke dhore rakha
    triggered_sign = None   # trigger howa sign (banner e dekhabe)
    triggered_until = 0.0   # banner kotokkhon dekhabe

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Camera theke frame asche na. Connection check koro.")
                break

            if mirror:
                frame = cv2.flip(frame, 1)   # aynar moto - haat narale sohoj lage

            # MediaPipe RGB chay, OpenCV dey BGR - tai bodle nite hoy
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((time.time() - start_time) * 1000)
            last_raw = frame.copy()

            # Background mode: blur / invisible (effect gulo er upore bosbe)
            if BG_MODES[bg_mode] != "Off":
                seg = segmenter.segment_for_video(mp_image, timestamp_ms)
                if seg.confidence_masks:
                    person_mask = seg.confidence_masks[0].numpy_view()
                    frame = apply_background(
                        frame, person_mask, BG_MODES[bg_mode], empty_room)

            results = landmarker.detect_for_video(mp_image, timestamp_ms)

            hand_count = 0
            current_sign = None
            if results.hand_landmarks:
                hand_count = len(results.hand_landmarks)
                for landmarks, handedness in zip(
                    results.hand_landmarks, results.handedness
                ):
                    label = handedness[0].category_name  # "Left" / "Right"
                    sign, up = recognize_sign(landmarks)
                    if sign and current_sign is None:
                        current_sign = sign
                    text = f"{label}: {sign or sum(up)}"
                    draw_hand(frame, landmarks, text)

            # Mukh + Sharingan chokh
            if eyes_on:
                face_results = face_landmarker.detect_for_video(
                    mp_image, timestamp_ms)
                if face_results.face_landmarks:
                    angle = (time.time() - start_time) * 1.2  # tomoe ghore
                    draw_eyes(frame, face_results.face_landmarks[0], angle)

            # Sign dhore rakha: HOLD_SECONDS dhore rakhle trigger
            now_t = time.time()
            if current_sign != held_sign:
                held_sign = current_sign
                held_since = now_t
            hold_progress = 0.0
            if held_sign:
                hold_progress = min((now_t - held_since) / HOLD_SECONDS, 1.0)
                if hold_progress >= 1.0 and triggered_sign != held_sign:
                    triggered_sign = held_sign
                    triggered_until = now_t + 1.5
                    print(f"SIGN TRIGGERED: {held_sign}")
            if not held_sign:
                triggered_sign = None   # sign charlei abar trigger hote parbe

            now = time.time()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)   # smooth FPS

            draw_hud(frame, fps, hand_count, camera_index)
            cv2.putText(
                frame, f"Background: {BG_MODES[bg_mode]}", (12, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA,
            )
            if BG_MODES[bg_mode] == "Invisible" and empty_room is None:
                cv2.putText(
                    frame, "Age camera theke sore R chap diye khali room capture koro",
                    (12, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 165, 255), 2, cv2.LINE_AA,
                )

            # Niche sign er nam + dhore rakhar progress bar
            fh, fw = frame.shape[:2]
            if held_sign:
                cv2.putText(
                    frame, f"Sign: {held_sign}", (12, fh - 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA,
                )
                cv2.rectangle(frame, (12, fh - 24), (212, fh - 12),
                              (255, 255, 255), 1)
                cv2.rectangle(frame, (12, fh - 24),
                              (12 + int(200 * hold_progress), fh - 12),
                              (0, 255, 0), cv2.FILLED)

            # Trigger hole majhkhane boro kore dekhabe
            if triggered_sign and now_t < triggered_until:
                text = f"{triggered_sign}!"
                (tw, _), _ = cv2.getTextSize(
                    text, cv2.FONT_HERSHEY_SIMPLEX, 1.6, 3)
                cv2.putText(
                    frame, text, ((fw - tw) // 2, fh // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 255), 3, cv2.LINE_AA,
                )

            cv2.imshow(WINDOW, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):       # Q / Esc
                break
            elif key in (ord("c"), ord("C")):          # porer camera
                cap.release()
                new_cap, new_index = find_camera(camera_index + 1)
                if new_cap is None:
                    print("Ar kono camera paoa gelo na, ager tay fire jacchi.")
                    cap, camera_index = find_camera(camera_index)
                    if cap is None:
                        break
                else:
                    cap, camera_index = new_cap, new_index
                    print(f"Camera bodle gelo: index {camera_index}")
            elif key in (ord("f"), ord("F")):
                mirror = not mirror
                print("Mirror flip:", "ON" if mirror else "OFF")
            elif key in (ord("e"), ord("E")):
                eyes_on = not eyes_on
                print("Sharingan eyes:", "ON" if eyes_on else "OFF")
            elif key in (ord("b"), ord("B")):
                bg_mode = (bg_mode + 1) % len(BG_MODES)
                print("Background mode:", BG_MODES[bg_mode])
            elif key in (ord("r"), ord("R")):
                if last_raw is not None:
                    empty_room = last_raw.copy()
                    print("Khali room capture holo! Ebar samne asho, B chap diye Invisible koro.")
            elif key in (ord("s"), ord("S")):
                os.makedirs("screenshots", exist_ok=True)
                shot_count += 1
                path = os.path.join("screenshots", f"shot-{shot_count}.png")
                cv2.imwrite(path, frame)
                print("Screenshot save holo:", path)
    finally:
        landmarker.close()
        face_landmarker.close()
        segmenter.close()
        cap.release()
        cv2.destroyAllWindows()
        print("Bondho holo. Phase 4 sesh!")


if __name__ == "__main__":
    main()
