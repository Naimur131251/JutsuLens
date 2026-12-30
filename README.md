# JutsuLens

Use jutsu, anime effects and magic with your webcam — triggered by hand signs
and voice. Built step by step with Python, OpenCV and MediaPipe. Runs fully
on your own PC, no GPU needed.

## Current status

- **Phase 1 — Hand tracking** ✅
  Webcam opens, both hands are tracked with landmarks, fingertip markers,
  Left/Right labels and live FPS.
- **Phase 2 — Hand sign recognition** ✅
  Recognizes Open Palm, Fist, Peace, Point, Thumbs Up, Rock, Three, Four
  and OK. Hold a sign for about a second to trigger it.
- **Phase 3 — Face + Sharingan eyes** ✅
  Face tracking with rotating red Sharingan eyes (press `E` to toggle).
- **Phase 4 — Body mask** ✅
  Background blur and invisibility (press `B` to switch mode, `R` to capture the empty room first).
- **Phase 5 — Particles** ✅
  Smoke, palm fire and a crow flock, triggered by hand signs (Peace = crows, Fist = smoke, Open Palm = fire).
- **Phase 6 — Itachi transformation + Shadow Clone** ✅
  Rock sign dissolves you into smoke and crows and brings you back; Three sign summons two clones that move with you.
- **Phase 7 — Rasengan, Chidori, Fireball** ✅
  Point sign = spinning Rasengan, Thumbs Up = Chidori lightning, OK sign = Fireball from the mouth, Four = release all.
- **Phase 8 — Voice control** ✅
  Offline Vosk voice commands: say "Shadow Clone Jutsu", "Rasengan", "Chidori", "Fireball Jutsu", "Release" and more.
- **Phase 9 — Panel + Virtual Camera** ✅
  Clickable control panel, AFK mode, and virtual camera output for Discord/Meet/Zoom calls.
- **Complete Edition — All Spells** ✅
  Amaterasu, Rasenshuriken, Susanoo, Kurama Cloak, Domain Expansion, Hollow Purple, Kamehameha, Water/Flame Breathing, Lumos, Patronus and Portal — by voice, panel button or hand sign.

## Roadmap

1. Hand tracking
2. Hand sign recognition
3. Face tracking + Sharingan eyes ✅
4. Body mask (background change, invisibility) ✅
5. Particle system (smoke, fire, crows) ✅
6. Itachi crow transformation + Shadow Clone ✅
7. Rasengan, Chidori, Fireball ✅ — then more spells one by one
8. Voice control ("Shadow Clone Jutsu!") ✅
9. Control panel + virtual camera for calls ✅

## Run it (Windows)

Requirements: Python 3.9–3.14 and a webcam.

1. Download or clone this repo.
2. Double-click `start.bat`.
   - First run creates a virtual environment and installs the libraries
     (internet needed, one time only).
   - After that it opens the camera directly.
3. Hold your hand in front of the camera.

Keys: `Q` quit · `C` next camera · `S` screenshot · `F` mirror flip

## Tech

- Python
- OpenCV — camera and drawing
- MediaPipe Tasks (`HandLandmarker`) — hand tracking, CPU only
