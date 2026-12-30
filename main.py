"""
JutsuLens - Complete Edition - All Spells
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

import json
import math
import os
import queue
import random
import sys
import threading
import time
import urllib.request
import zipfile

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

WINDOW = "JutsuLens - Complete Edition - All Spells"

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


def _shift(img, dx):
    """Chhobi/mask ke dan-bam soray, faka jayga 0."""
    out = np.zeros_like(img)
    w = img.shape[1]
    if dx > 0:
        out[:, dx:] = img[:, :w - dx]
    elif dx < 0:
        out[:, :w + dx] = img[:, -dx:]
    else:
        out[:] = img
    return out


def _person_alpha(frame, person_mask):
    h, w = frame.shape[:2]
    mask = cv2.resize(person_mask, (w, h))
    mask = cv2.GaussianBlur(mask, (7, 7), 0)
    return np.clip(mask, 0.0, 1.0)[:, :, None]


def add_shadow_clones(frame, raw, person_mask):
    """Dui pashe nijer clone bosay - clone rao tomar sathe nore."""
    alpha = _person_alpha(frame, person_mask)
    out = frame.astype(np.float32)
    for dx in (-195, 195):
        clone = _shift(raw, dx).astype(np.float32) * 0.92   # ektu ondhokar
        a = _shift(alpha, dx)
        out = clone * a + out * (1 - a)
    # Majhkhane asol tumi sobar upore
    out = raw.astype(np.float32) * alpha + out * (1 - alpha)
    return out.astype(np.uint8)


def itachi_frame(frame, raw, person_mask, empty_room, person_alpha):
    """Shorir aste aste gayeb / fire asha - Itachi transformation."""
    alpha = _person_alpha(frame, person_mask) * person_alpha
    if empty_room is not None:
        bg = empty_room
    else:
        bg = cv2.GaussianBlur(raw, (55, 55), 0)
    out = raw.astype(np.float32) * alpha + bg.astype(np.float32) * (1 - alpha)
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


VOICE_COMMANDS = [
    "shadow clone jutsu", "shadow clone", "rasengan", "chidori",
    "fireball jutsu", "fireball", "amaterasu", "sharingan",
    "crow jutsu", "itachi", "release", "invisible", "blur", "normal",
    "domain expansion", "kamehameha", "lumos", "patronus",
    "water breathing", "flame breathing", "rasenshuriken",
    "hollow purple", "portal", "susanoo", "kurama",
    "[unk]",
]

VOICE_MODEL_DIR = os.path.join(BASE_DIR, "vosk-model-small-en-us-0.15")
VOICE_MODEL_URL = ("https://alphacephei.com/vosk/models/"
                   "vosk-model-small-en-us-0.15.zip")


class VoiceListener:
    """Offline voice command (Vosk) - alada thread e shune, camera atkay na."""

    def __init__(self):
        self.texts = queue.Queue()
        self.status = "off"
        self.running = False
        self.thread = None

    def start(self):
        if self.running:
            return
        self.running = True
        self.status = "starting"
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        self.status = "off"

    def _ensure_model(self):
        if os.path.isdir(VOICE_MODEL_DIR):
            return True
        print("Prothombar voice model download hocche (~40 MB, internet lagbe)...")
        self.status = "downloading model 0%"
        zip_path = VOICE_MODEL_DIR + ".zip"

        def progress(blocks, block_size, total):
            if total > 0:
                pct = min(100, blocks * block_size * 100 // total)
                self.status = f"downloading model {pct}%"

        try:
            urllib.request.urlretrieve(VOICE_MODEL_URL, zip_path, progress)
            self.status = "loading model"
            with zipfile.ZipFile(zip_path) as z:
                z.extractall(BASE_DIR)
            os.remove(zip_path)
        except Exception as e:
            print("Voice model download holo na:", e)
            return False
        print("Voice model ready!")
        return True

    def _run(self):
        try:
            import sounddevice as sd
            from vosk import KaldiRecognizer, Model, SetLogLevel
            SetLogLevel(-1)
            if not self._ensure_model():
                self.status = "model nai"
                self.running = False
                return
            model = Model(VOICE_MODEL_DIR)
            rec = KaldiRecognizer(model, 16000, json.dumps(VOICE_COMMANDS))
            audio_q = queue.Queue()

            def callback(indata, frames, time_info, status):
                audio_q.put(bytes(indata))

            with sd.RawInputStream(samplerate=16000, blocksize=8000,
                                   dtype="int16", channels=1,
                                   callback=callback):
                self.status = "listening"
                print("Voice chalu! Bolo: 'Shadow Clone Jutsu', 'Rasengan', "
                      "'Chidori', 'Fireball Jutsu', 'Release'...")
                while self.running:
                    try:
                        data = audio_q.get(timeout=0.5)
                    except queue.Empty:
                        continue
                    if rec.AcceptWaveform(data):
                        text = json.loads(rec.Result()).get("text", "").strip()
                        if text and text != "[unk]":
                            print("Shunlam:", text)
                            self.texts.put(text)
        except Exception as e:
            print("Voice chalu holo na:", e)
            print("Mic lagano ache kina check koro (C270 er mic).")
            self.status = "error"
            self.running = False


PANEL_BUTTONS = [
    ("Shadow Clone", "shadow clone"),
    ("Rasengan", "rasengan"),
    ("Chidori", "chidori"),
    ("Fireball", "fireball"),
    ("Itachi", "itachi"),
    ("Crows", "crows"),
    ("Smoke", "smoke"),
    ("Palm Fire", "palm fire"),
    ("Sharingan", "sharingan toggle"),
    ("Background", "background cycle"),
    ("AFK Mode", "afk"),
    ("Virtual Camera", "virtual camera"),
    ("Amaterasu", "amaterasu"),
    ("Domain Expansion", "domain expansion"),
    ("Kamehameha", "kamehameha"),
    ("Lumos", "lumos"),
    ("Patronus", "patronus"),
    ("Water Breathing", "water breathing"),
    ("Flame Breathing", "flame breathing"),
    ("Rasenshuriken", "rasenshuriken"),
    ("Hollow Purple", "hollow purple"),
    ("Portal", "portal"),
    ("Susanoo", "susanoo"),
    ("Kurama Cloak", "kurama"),
    ("RELEASE", "release"),
]


def start_panel(cmd_queue):
    """Chhoto control panel - button chaplei jutsu. Alada thread e chole."""
    def run():
        try:
            import tkinter as tk
            root = tk.Tk()
            root.title("JutsuLens Panel")
            root.configure(bg="#14141f")
            root.attributes("-topmost", True)
            tk.Label(root, text="JutsuLens", font=("Segoe UI", 16, "bold"),
                     fg="#ff3355", bg="#14141f").pack(pady=(10, 2))
            tk.Label(root, text="Sign, voice, ba button - jekono bhabe jutsu!",
                     font=("Segoe UI", 9), fg="#aaaaaa",
                     bg="#14141f").pack(pady=(0, 8))
            grid = tk.Frame(root, bg="#14141f")
            grid.pack(padx=10)
            for i, (label, cmd) in enumerate(PANEL_BUTTONS):
                tk.Button(
                    grid, text=label, width=19, font=("Segoe UI", 10),
                    bg="#23233a", fg="white", activebackground="#ff3355",
                    activeforeground="white", relief="flat", pady=4,
                    command=lambda c=cmd: cmd_queue.put(c),
                ).grid(row=i // 2, column=i % 2, padx=4, pady=3)
            tk.Label(root, text="Camera window te Q = bondho",
                     font=("Segoe UI", 9), fg="#777777",
                     bg="#14141f").pack(pady=8)
            root.mainloop()
        except Exception as e:
            print("Panel khullo na:", e)
    threading.Thread(target=run, daemon=True).start()


class Particles:
    """Dhowa, agun ar kaak - sob particle ek jaygay."""

    def __init__(self):
        self.items = []

    def smoke_burst(self, cx, cy, count=70):
        for _ in range(count):
            a = random.uniform(0, 2 * math.pi)
            sp = random.uniform(20, 130)
            self.items.append({
                "kind": "smoke", "x": cx + random.uniform(-40, 40),
                "y": cy + random.uniform(-30, 30),
                "vx": math.cos(a) * sp, "vy": math.sin(a) * sp - 30,
                "life": 0.0, "max": random.uniform(0.9, 1.8),
                "size": random.uniform(14, 34),
            })

    def fire(self, cx, cy, count=6):
        for _ in range(count):
            self.items.append({
                "kind": "fire", "x": cx + random.uniform(-16, 16),
                "y": cy + random.uniform(-6, 6),
                "vx": random.uniform(-25, 25), "vy": random.uniform(-170, -90),
                "life": 0.0, "max": random.uniform(0.35, 0.8),
                "size": random.uniform(6, 15),
            })

    def crow_burst(self, cx, cy, count=26):
        for _ in range(count):
            a = random.uniform(-math.pi, 0)          # uporer dike ure jabe
            sp = random.uniform(120, 320)
            self.items.append({
                "kind": "crow", "x": cx + random.uniform(-60, 60),
                "y": cy + random.uniform(-50, 50),
                "vx": math.cos(a) * sp, "vy": math.sin(a) * sp,
                "life": 0.0, "max": random.uniform(2.2, 3.6),
                "size": random.uniform(9, 17),
                "flap": random.uniform(0, 6.28),
            })

    def update_draw(self, frame, dt):
        alive = []
        smoke_layer = None
        for p in self.items:
            p["life"] += dt
            if p["life"] >= p["max"]:
                continue
            alive.append(p)
            t = p["life"] / p["max"]                  # 0 theke 1
            if p["kind"] == "smoke":
                p["x"] += p["vx"] * dt
                p["y"] += p["vy"] * dt
                p["vx"] *= 0.96
                p["vy"] = p["vy"] * 0.96 - 18 * dt    # dhowa upore uthe
                if smoke_layer is None:
                    smoke_layer = frame.copy()
                gray = int(200 - 60 * t)
                cv2.circle(smoke_layer, (int(p["x"]), int(p["y"])),
                           int(p["size"] * (0.6 + t)), (gray, gray, gray),
                           cv2.FILLED)
            elif p["kind"] == "fire":
                p["x"] += p["vx"] * dt + random.uniform(-30, 30) * dt
                p["y"] += p["vy"] * dt
                # holud -> komola -> laal
                if t < 0.35:
                    color = (0, 220, 255)
                elif t < 0.7:
                    color = (0, 140, 255)
                else:
                    color = (0, 60, 220)
                cv2.circle(frame, (int(p["x"]), int(p["y"])),
                           max(1, int(p["size"] * (1 - t))), color, cv2.FILLED)
            else:  # crow
                p["x"] += p["vx"] * dt
                p["y"] += p["vy"] * dt
                p["vy"] -= 26 * dt                    # aro upore
                p["flap"] += dt * 16
                s = p["size"]
                wing = math.sin(p["flap"]) * s * 0.9
                cx, cy = int(p["x"]), int(p["y"])
                # dana (dui pashe rekha) + shorir
                cv2.line(frame, (cx - int(s * 1.5), cy - int(wing)),
                         (cx, cy), (15, 15, 15), 3, cv2.LINE_AA)
                cv2.line(frame, (cx + int(s * 1.5), cy - int(wing)),
                         (cx, cy), (15, 15, 15), 3, cv2.LINE_AA)
                cv2.ellipse(frame, (cx, cy), (int(s * 0.55), int(s * 0.34)),
                            0, 0, 360, (10, 10, 10), cv2.FILLED)
                cv2.circle(frame, (cx + int(s * 0.55), cy - int(s * 0.2)),
                          max(2, int(s * 0.26)), (10, 10, 10), cv2.FILLED)
        self.items = alive[-500:]                     # beshi hole purono bad
        if smoke_layer is not None:
            cv2.addWeighted(smoke_layer, 0.55, frame, 0.45, 0, frame)
        return frame


def draw_rasengan(frame, center, t):
    """Neel ghurnayman chakra bol - talur upore."""
    cx, cy = center[0], center[1] - 46
    glow = frame.copy()
    cv2.circle(glow, (cx, cy), 58, (255, 180, 60), cv2.FILLED)
    cv2.addWeighted(glow, 0.30, frame, 0.70, 0, frame)
    cv2.circle(frame, (cx, cy), 40, (255, 200, 90), cv2.FILLED)
    cv2.circle(frame, (cx, cy), 30, (255, 225, 160), cv2.FILLED)
    cv2.circle(frame, (cx, cy), 18, (255, 245, 220), cv2.FILLED)
    # Ghurnayman rekha (spiral)
    for k in range(3):
        pts = []
        for i in range(28):
            a = t * 9 + k * 2.09 + i * 0.32
            r = 6 + i * 1.25
            pts.append((int(cx + r * math.cos(a)), int(cy + r * math.sin(a))))
        for a, b in zip(pts, pts[1:]):
            cv2.line(frame, a, b, (255, 255, 255), 2, cv2.LINE_AA)


def draw_chidori(frame, center, particles):
    """Haate bidyut - proti frame e notun baj."""
    cx, cy = center
    glow = frame.copy()
    cv2.circle(glow, center, 52, (255, 240, 180), cv2.FILLED)
    cv2.addWeighted(glow, 0.28, frame, 0.72, 0, frame)
    for _ in range(9):
        a = random.uniform(0, 2 * math.pi)
        x, y = cx, cy
        for step in range(4):
            nx = x + int(math.cos(a) * random.uniform(18, 38)
                         + random.uniform(-14, 14))
            ny = y + int(math.sin(a) * random.uniform(18, 38)
                         + random.uniform(-14, 14))
            cv2.line(frame, (x, y), (nx, ny), (255, 255, 240), 2, cv2.LINE_AA)
            cv2.line(frame, (x, y), (nx, ny), (255, 220, 120), 1, cv2.LINE_AA)
            x, y = nx, ny
    particles.fire(cx, cy, 2)   # chhoto fulki


def draw_fireball(frame, center, t):
    """Mukh theke aguner bol camera-r dike boro hoye ashe. t: 0 theke 1."""
    cx, cy = center
    radius = int(24 + 250 * t * t)
    layer = frame.copy()
    cv2.circle(layer, (cx, cy), radius, (0, 90, 255), cv2.FILLED)
    cv2.circle(layer, (cx, cy), int(radius * 0.72), (0, 150, 255), cv2.FILLED)
    cv2.circle(layer, (cx, cy), int(radius * 0.45), (0, 210, 255), cv2.FILLED)
    cv2.circle(layer, (cx, cy), int(radius * 0.22), (180, 240, 255), cv2.FILLED)
    alpha = 0.92 if t < 0.75 else 0.92 * (1 - (t - 0.75) / 0.25)
    cv2.addWeighted(layer, alpha, frame, 1 - alpha, 0, frame)


def draw_black_flames(frame, center, particles):
    """Amaterasu - kaalo agun, laal kinara."""
    cx, cy = center
    for _ in range(7):
        x = cx + random.randint(-46, 46)
        y = cy + random.randint(-8, 14)
        h = random.randint(46, 110)
        w = random.randint(12, 26)
        pts = np.array([[x - w, y], [x + w, y], [x + random.randint(-8, 8), y - h]])
        cv2.fillPoly(frame, [pts], (8, 8, 12))
        cv2.polylines(frame, [pts], True, (30, 30, 160), 1, cv2.LINE_AA)
    particles.smoke_burst(cx, cy - 60, 2)


def draw_domain(frame, t):
    """Domain Expansion - ondhokar jogot, laal chaand, ghurnayman ring."""
    h, w = frame.shape[:2]
    dark = frame.copy()
    cv2.rectangle(dark, (0, 0), (w, h), (16, 6, 24), cv2.FILLED)
    cv2.addWeighted(dark, 0.62, frame, 0.38, 0, frame)
    cv2.circle(frame, (w - 110, 92), 52, (30, 30, 190), cv2.FILLED)
    cv2.circle(frame, (w - 110, 92), 52, (60, 60, 255), 2, cv2.LINE_AA)
    for r in (150, 210, 270):
        cv2.ellipse(frame, (w // 2, h // 2), (r, int(r * 0.62)),
                    (t * 24) % 360, 0, 300, (90, 40, 160), 2, cv2.LINE_AA)


def draw_kamehameha(frame, center, t):
    """Charge bol, tarpor bishal neel beam. t: 0 theke 1."""
    cx, cy = center
    h, w = frame.shape[:2]
    if t < 0.35:      # charge
        r = int(14 + 60 * (t / 0.35))
        cv2.circle(frame, (cx, cy), r, (255, 220, 140), cv2.FILLED)
        cv2.circle(frame, (cx, cy), int(r * 0.6), (255, 245, 220), cv2.FILLED)
        return
    bt = (t - 0.35) / 0.65
    beam_h = int(46 + 90 * math.sin(min(bt, 1) * math.pi))
    layer = frame.copy()
    cv2.rectangle(layer, (cx, cy - beam_h), (w, cy + beam_h),
                  (255, 190, 70), cv2.FILLED)
    cv2.rectangle(layer, (cx, cy - beam_h // 2), (w, cy + beam_h // 2),
                  (255, 240, 200), cv2.FILLED)
    cv2.circle(layer, (cx, cy), beam_h + 16, (255, 220, 140), cv2.FILLED)
    cv2.addWeighted(layer, 0.88, frame, 0.12, 0, frame)


def draw_lumos(frame, center):
    """Anguler mathay ujjol alo, puro screen halka ujjol."""
    bright = cv2.convertScaleAbs(frame, alpha=1.22, beta=26)
    cv2.addWeighted(bright, 0.65, frame, 0.35, 0, frame)
    glow = frame.copy()
    cv2.circle(glow, center, 66, (220, 245, 255), cv2.FILLED)
    cv2.addWeighted(glow, 0.45, frame, 0.55, 0, frame)
    cv2.circle(frame, center, 15, (255, 255, 255), cv2.FILLED)


def draw_patronus(frame, t):
    """Ujjol neel-saada horin doure jay. t: 0 theke 1."""
    h, w = frame.shape[:2]
    x = int(-140 + (w + 280) * t)
    y = int(h * 0.66 - abs(math.sin(t * 22)) * 26)
    s = 1.0
    layer = frame.copy()
    color = (255, 235, 190)
    cv2.ellipse(layer, (x, y), (62, 30), 0, 0, 360, color, cv2.FILLED)
    cv2.line(layer, (x + 48, y - 16), (x + 78, y - 52), color, 17, cv2.LINE_AA)
    cv2.ellipse(layer, (x + 86, y - 58), (20, 12), -24, 0, 360, color, cv2.FILLED)
    for dx, dy in [(-18, -34), (6, -40)]:       # shing
        cv2.line(layer, (x + 80, y - 66), (x + 80 + dx, y - 66 + dy),
                 color, 5, cv2.LINE_AA)
    leg = int(math.sin(t * 40) * 34)
    for lx, ph in [(-42, leg), (-26, -leg), (36, -leg), (50, leg)]:
        cv2.line(layer, (x + lx, y + 22), (x + lx + ph, y + 78),
                 color, 10, cv2.LINE_AA)
    cv2.addWeighted(layer, 0.62, frame, 0.38, 0, frame)


def draw_breathing(frame, center, t, color):
    """Water/Flame Breathing - haater charpashe ghurnayman dhar."""
    cx, cy = center
    for k in range(3):
        pts = []
        for i in range(40):
            a = t * 6 + k * 2.09 + i * 0.22
            r = 34 + i * 2.6
            pts.append((int(cx + r * math.cos(a)),
                        int(cy + r * 0.72 * math.sin(a))))
        for a, b in zip(pts, pts[1:]):
            cv2.line(frame, a, b, color, 4, cv2.LINE_AA)
            cv2.line(frame, a, b, (255, 255, 255), 1, cv2.LINE_AA)


def draw_rasenshuriken(frame, center, t):
    """Rasengan + 4 boro blade, druto ghore."""
    cx, cy = center[0], center[1] - 52
    for k in range(4):
        a = t * 14 + k * math.pi / 2
        tip = (int(cx + 96 * math.cos(a)), int(cy + 96 * math.sin(a) * 0.8))
        side = a + 0.5
        base = (int(cx + 30 * math.cos(side)), int(cy + 30 * math.sin(side)))
        pts = np.array([(cx, cy), tip, base])
        cv2.fillPoly(frame, [pts], (255, 225, 170))
    draw_rasengan(frame, (cx, cy + 46), t)


def draw_hollow_purple(frame, center, t):
    """Beguni bol boro hoye camera-r dike. t: 0 theke 1."""
    cx, cy = center
    radius = int(18 + 210 * t * t)
    layer = frame.copy()
    cv2.circle(layer, (cx, cy), radius, (200, 40, 160), cv2.FILLED)
    cv2.circle(layer, (cx, cy), int(radius * 0.66), (230, 90, 200), cv2.FILLED)
    cv2.circle(layer, (cx, cy), int(radius * 0.34), (255, 210, 245), cv2.FILLED)
    alpha = 0.9 if t < 0.75 else 0.9 * (1 - (t - 0.75) / 0.25)
    cv2.addWeighted(layer, alpha, frame, 1 - alpha, 0, frame)


def draw_portal(frame, center, t):
    """Doctor Strange portal - komola ghurnayman ring, fulki."""
    cx, cy = center[0], center[1] - 40
    for r, thick in [(86, 5), (72, 3), (58, 2)]:
        cv2.circle(frame, (cx, cy), r, (0, 150, 255), thick, cv2.LINE_AA)
    for i in range(26):
        a = t * 7 + i * (2 * math.pi / 26)
        x = int(cx + 86 * math.cos(a) + random.uniform(-5, 5))
        y = int(cy + 86 * math.sin(a) + random.uniform(-5, 5))
        cv2.circle(frame, (x, y), random.randint(1, 3), (0, 190, 255),
                   cv2.FILLED)
    for k in range(4):
        a = -t * 5 + k * math.pi / 2
        cv2.line(frame, (cx, cy),
                 (int(cx + 58 * math.cos(a)), int(cy + 58 * math.sin(a))),
                 (0, 170, 255), 2, cv2.LINE_AA)


def draw_aura(frame, person_mask, color, thickness=17):
    """Shorirer charpashe ujjol aura (Kurama cloak / Susanoo)."""
    h, w = frame.shape[:2]
    mask = cv2.resize(person_mask, (w, h))
    mask_u8 = (np.clip(mask, 0, 1) * 255).astype(np.uint8)
    kernel = np.ones((thickness, thickness), np.uint8)
    dilated = cv2.dilate(mask_u8, kernel)
    edge = cv2.subtract(dilated, mask_u8).astype(np.float32) / 255.0
    edge = cv2.GaussianBlur(edge, (15, 15), 0)[:, :, None]
    glow = np.zeros_like(frame, dtype=np.float32)
    glow[:] = color
    out = frame.astype(np.float32) * (1 - edge * 0.85) + glow * edge * 0.85
    return out.astype(np.uint8)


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
    print("JutsuLens - Complete Edition - All Spells")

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
    particles = Particles()
    fire_on = False         # talu te agun (2 key / Open Palm sign)
    last_palm = None        # haater talur jayga (pixel)
    prev_frame_t = time.time()
    clones_on = False       # Shadow Clone (5 key / Three sign)
    rasengan_on = False     # Point sign / 6 key
    chidori_on = False      # Thumbs Up sign / 7 key
    fireball_start = None   # OK sign / 8 key
    last_mouth = None
    voice = VoiceListener()
    voice.start()           # voice nije thekei chalu (V diye off/on)
    last_heard = ""
    last_heard_until = 0.0
    panel_cmds = queue.Queue()
    start_panel(panel_cmds)
    afk_on = False
    vcam = None             # virtual camera (T key / panel button)
    spells = set()          # chalu toggle spell gulo
    kame_start = None
    hollow_start = None
    patronus_start = None
    last_mask = None
    transform_start = None  # Itachi transformation shuru (4 key / Rock sign)
    transform_spawned = set()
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

            # Body mask: background / clone / Itachi transformation
            transforming = transform_start is not None
            if (BG_MODES[bg_mode] != "Off" or clones_on or transforming
                    or "kurama" in spells or "susanoo" in spells):
                seg = segmenter.segment_for_video(mp_image, timestamp_ms)
                if seg.confidence_masks:
                    person_mask = seg.confidence_masks[0].numpy_view()
                    last_mask = person_mask
                    if transforming:
                        t = time.time() - transform_start
                        fh3, fw3 = frame.shape[:2]
                        if t < 0.7:
                            p_alpha = 1.0 - t / 0.7
                            if "go" not in transform_spawned:
                                transform_spawned.add("go")
                                particles.smoke_burst(fw3 // 2, fh3 // 2, 90)
                                particles.crow_burst(fw3 // 2, fh3 // 2, 34)
                        elif t < 2.4:
                            p_alpha = 0.0
                        elif t < 3.1:
                            p_alpha = (t - 2.4) / 0.7
                            if "back" not in transform_spawned:
                                transform_spawned.add("back")
                                particles.smoke_burst(fw3 // 2, fh3 // 2, 90)
                                particles.crow_burst(fw3 // 2, fh3 // 2, 22)
                        else:
                            p_alpha = 1.0
                            transform_start = None
                            print("Itachi transformation sesh!")
                        frame = itachi_frame(frame, last_raw, person_mask,
                                             empty_room, p_alpha)
                    else:
                        if BG_MODES[bg_mode] != "Off":
                            frame = apply_background(
                                frame, person_mask, BG_MODES[bg_mode], empty_room)
                        if clones_on:
                            frame = add_shadow_clones(frame, last_raw, person_mask)
                        if "kurama" in spells:
                            frame = draw_aura(frame, person_mask, (0, 120, 255))
                        if "susanoo" in spells:
                            frame = draw_aura(frame, person_mask,
                                              (220, 80, 160), 27)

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
                        fh0, fw0 = frame.shape[:2]
                        palm = landmarks[9]
                        last_palm = (int(palm.x * fw0), int(palm.y * fh0))
                    text = f"{label}: {sign or sum(up)}"
                    draw_hand(frame, landmarks, text)

            # Mukh + Sharingan chokh
            if eyes_on or fireball_start is not None:
                face_results = face_landmarker.detect_for_video(
                    mp_image, timestamp_ms)
                if face_results.face_landmarks:
                    angle = (time.time() - start_time) * 1.2  # tomoe ghore
                    if eyes_on:
                        draw_eyes(frame, face_results.face_landmarks[0], angle)
                    fh4, fw4 = frame.shape[:2]
                    mouth = face_results.face_landmarks[0][13]
                    last_mouth = (int(mouth.x * fw4), int(mouth.y * fh4))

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
                    # Sign diye effect: Peace = kaak, Fist = dhowa,
                    # Open Palm = talu te agun on/off
                    fh1, fw1 = frame.shape[:2]
                    cx, cy = last_palm or (fw1 // 2, fh1 // 2)
                    if held_sign == "Peace":
                        particles.crow_burst(fw1 // 2, fh1 // 2)
                    elif held_sign == "Fist":
                        particles.smoke_burst(cx, cy)
                    elif held_sign == "Open Palm":
                        fire_on = not fire_on
                        print("Palm fire:", "ON" if fire_on else "OFF")
                    elif held_sign == "Rock":
                        if transform_start is None:
                            transform_start = time.time()
                            transform_spawned = set()
                            print("ITACHI TRANSFORMATION!")
                    elif held_sign == "Three":
                        clones_on = not clones_on
                        if clones_on:
                            particles.smoke_burst(cx, cy, 60)
                        print("Shadow Clone:", "ON" if clones_on else "OFF")
                    elif held_sign == "Point":
                        rasengan_on = not rasengan_on
                        chidori_on = False
                        print("RASENGAN:", "ON" if rasengan_on else "OFF")
                    elif held_sign == "Thumbs Up":
                        chidori_on = not chidori_on
                        rasengan_on = False
                        print("CHIDORI:", "ON" if chidori_on else "OFF")
                    elif held_sign == "OK":
                        fireball_start = time.time()
                        print("FIREBALL JUTSU!")
                    elif held_sign == "Four":
                        rasengan_on = chidori_on = fire_on = clones_on = False
                        particles.items = []
                        print("RELEASE! Sob effect bondho.")
            if not held_sign:
                triggered_sign = None   # sign charlei abar trigger hote parbe

            # Voice + panel command execute
            pending_cmds = []
            while not voice.texts.empty():
                pending_cmds.append(voice.texts.get())
            while not panel_cmds.empty():
                pending_cmds.append(panel_cmds.get())
            for cmd in pending_cmds:
                last_heard = cmd
                last_heard_until = time.time() + 2.5
                fh6, fw6 = frame.shape[:2]
                cx6, cy6 = last_palm or (fw6 // 2, fh6 // 2)
                if "shadow clone" in cmd:
                    if not clones_on:
                        clones_on = True
                        particles.smoke_burst(fw6 // 2, fh6 // 2, 70)
                    print("SHADOW CLONE JUTSU!")
                elif "rasengan" in cmd:
                    rasengan_on = not rasengan_on
                    chidori_on = False
                elif "chidori" in cmd:
                    chidori_on = not chidori_on
                    rasengan_on = False
                elif "fireball" in cmd:
                    fireball_start = time.time()
                elif "amaterasu" in cmd:
                    eyes_on = True
                    spells.symmetric_difference_update({"amaterasu"})
                    print("AMATERASU:", "ON" if "amaterasu" in spells else "OFF")
                elif "domain expansion" in cmd:
                    spells.symmetric_difference_update({"domain"})
                    print("DOMAIN EXPANSION:",
                          "ON" if "domain" in spells else "OFF")
                elif "kamehameha" in cmd:
                    kame_start = time.time()
                    print("KAMEHAMEHA!")
                elif "lumos" in cmd:
                    spells.symmetric_difference_update({"lumos"})
                elif "patronus" in cmd:
                    patronus_start = time.time()
                    print("EXPECTO PATRONUM!")
                elif "water breathing" in cmd:
                    spells.symmetric_difference_update({"water"})
                elif "flame breathing" in cmd:
                    spells.symmetric_difference_update({"flame_breath"})
                elif "rasenshuriken" in cmd:
                    spells.symmetric_difference_update({"rasenshuriken"})
                    rasengan_on = False
                elif "hollow purple" in cmd:
                    hollow_start = time.time()
                    print("HOLLOW PURPLE!")
                elif "portal" in cmd:
                    spells.symmetric_difference_update({"portal"})
                elif "susanoo" in cmd:
                    spells.symmetric_difference_update({"susanoo"})
                elif "kurama" in cmd:
                    spells.symmetric_difference_update({"kurama"})
                elif "sharingan" in cmd:
                    eyes_on = True
                elif "crow" in cmd or "itachi" in cmd:
                    if transform_start is None:
                        transform_start = time.time()
                        transform_spawned = set()
                elif "release" in cmd:
                    rasengan_on = chidori_on = fire_on = clones_on = False
                    spells.clear()
                    particles.items = []
                    print("RELEASE!")
                elif "invisible" in cmd:
                    bg_mode = BG_MODES.index("Invisible")
                elif "blur" in cmd:
                    bg_mode = BG_MODES.index("Blur")
                elif "normal" in cmd:
                    bg_mode = 0
                elif cmd == "crows":
                    particles.crow_burst(fw6 // 2, fh6 // 2)
                elif cmd == "smoke":
                    particles.smoke_burst(cx6, cy6)
                elif cmd == "palm fire":
                    fire_on = not fire_on
                elif cmd == "sharingan toggle":
                    eyes_on = not eyes_on
                elif cmd == "background cycle":
                    bg_mode = (bg_mode + 1) % len(BG_MODES)
                elif cmd == "afk":
                    afk_on = not afk_on
                    print("AFK mode:", "ON" if afk_on else "OFF")
                elif cmd == "virtual camera":
                    if vcam is None:
                        try:
                            import pyvirtualcam
                            vcam = pyvirtualcam.Camera(
                                width=640, height=480, fps=30)
                            print("Virtual Camera ON:", vcam.device)
                            print("Call er app e camera hisebe "
                                  "'OBS Virtual Camera' bechhe nao.")
                        except Exception as e:
                            print("Virtual Camera chalu holo na:", e)
                            print("OBS Studio install thakte hobe.")
                    else:
                        vcam.close()
                        vcam = None
                        print("Virtual Camera OFF")

            # Particle update + aka (sob effect er upore)
            frame_dt = min(time.time() - prev_frame_t, 0.05)
            prev_frame_t = time.time()
            if fire_on and last_palm:
                particles.fire(last_palm[0], last_palm[1])
            frame = particles.update_draw(frame, frame_dt)
            if rasengan_on and last_palm:
                draw_rasengan(frame, last_palm, time.time() - start_time)
            if chidori_on and last_palm:
                draw_chidori(frame, last_palm, particles)
            if fireball_start is not None:
                ft = (time.time() - fireball_start) / 1.3
                if ft >= 1.0:
                    fireball_start = None
                else:
                    fh5, fw5 = frame.shape[:2]
                    draw_fireball(frame, last_mouth or (fw5 // 2, fh5 // 2), ft)

            # Complete Edition spell gulo
            spell_t = time.time() - start_time
            fh7, fw7 = frame.shape[:2]
            palm7 = last_palm or (fw7 // 2, fh7 // 2)
            if "domain" in spells:
                draw_domain(frame, spell_t)
            if "amaterasu" in spells:
                draw_black_flames(frame, (fw7 // 2, fh7 - 30), particles)
            if "lumos" in spells:
                draw_lumos(frame, palm7)
            if "water" in spells:
                draw_breathing(frame, palm7, spell_t, (255, 170, 40))
            if "flame_breath" in spells:
                draw_breathing(frame, palm7, spell_t, (0, 130, 255))
            if "rasenshuriken" in spells:
                draw_rasenshuriken(frame, palm7, spell_t)
            if "portal" in spells:
                draw_portal(frame, palm7, spell_t)
            if kame_start is not None:
                kt = (time.time() - kame_start) / 1.8
                if kt >= 1.0:
                    kame_start = None
                else:
                    draw_kamehameha(frame, palm7, kt)
            if hollow_start is not None:
                ht = (time.time() - hollow_start) / 1.3
                if ht >= 1.0:
                    hollow_start = None
                else:
                    draw_hollow_purple(frame, palm7, ht)
            if patronus_start is not None:
                pt = (time.time() - patronus_start) / 2.6
                if pt >= 1.0:
                    patronus_start = None
                else:
                    draw_patronus(frame, pt)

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
            if clones_on:
                cv2.putText(
                    frame, "Shadow Clone: ON", (12, 88),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA,
                )
            cv2.putText(
                frame, f"Voice: {voice.status}", (12, 114),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 255, 0) if voice.status == "listening" else (0, 165, 255),
                2, cv2.LINE_AA,
            )
            if last_heard and time.time() < last_heard_until:
                cv2.putText(
                    frame, f'Heard: "{last_heard}"', (12, 140),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA,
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

            if afk_on:
                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (fw, fh), (10, 10, 20),
                              cv2.FILLED)
                cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
                cv2.putText(frame, "I'll be back...", (fw // 2 - 150, fh // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255),
                            3, cv2.LINE_AA)
                cv2.putText(frame, "- JutsuLens", (fw // 2 - 70, fh // 2 + 44),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180),
                            2, cv2.LINE_AA)

            if vcam is not None:
                try:
                    vcam.send(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                except Exception as e:
                    print("Virtual Camera bondho hoye gelo:", e)
                    vcam = None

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
            elif key in (ord("t"), ord("T")):
                panel_cmds.put("virtual camera")
            elif key in (ord("v"), ord("V")):
                if voice.running:
                    voice.stop()
                    print("Voice bondho.")
                else:
                    voice.start()
                    print("Voice chalu hocche...")
            elif key in (ord("e"), ord("E")):
                eyes_on = not eyes_on
                print("Sharingan eyes:", "ON" if eyes_on else "OFF")
            elif key in (ord("b"), ord("B")):
                bg_mode = (bg_mode + 1) % len(BG_MODES)
                print("Background mode:", BG_MODES[bg_mode])
            elif key == ord("1"):
                fh2, fw2 = frame.shape[:2]
                cx, cy = last_palm or (fw2 // 2, fh2 // 2)
                particles.smoke_burst(cx, cy)
            elif key == ord("2"):
                fire_on = not fire_on
                print("Palm fire:", "ON" if fire_on else "OFF")
            elif key == ord("3"):
                fh2, fw2 = frame.shape[:2]
                particles.crow_burst(fw2 // 2, fh2 // 2)
            elif key == ord("4"):
                if transform_start is None:
                    transform_start = time.time()
                    transform_spawned = set()
                    print("ITACHI TRANSFORMATION!")
            elif key == ord("5"):
                clones_on = not clones_on
                if clones_on:
                    fh2, fw2 = frame.shape[:2]
                    particles.smoke_burst(fw2 // 2, fh2 // 2, 60)
                print("Shadow Clone:", "ON" if clones_on else "OFF")
            elif key == ord("6"):
                rasengan_on = not rasengan_on
                chidori_on = False
                print("RASENGAN:", "ON" if rasengan_on else "OFF")
            elif key == ord("7"):
                chidori_on = not chidori_on
                rasengan_on = False
                print("CHIDORI:", "ON" if chidori_on else "OFF")
            elif key == ord("8"):
                fireball_start = time.time()
                print("FIREBALL JUTSU!")
            elif key == ord("0"):
                particles.items = []
                fire_on = False
                clones_on = False
                rasengan_on = False
                chidori_on = False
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
        voice.stop()
        landmarker.close()
        face_landmarker.close()
        segmenter.close()
        cap.release()
        cv2.destroyAllWindows()
        print("Bondho holo. Complete Edition sesh!")


if __name__ == "__main__":
    main()
