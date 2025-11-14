import os, glob
import time
import threading
from collections import Counter, deque
from queue import SimpleQueue, Empty

import joblib
import numpy as np
import serial

try:
    from pynput.keyboard import Controller, Key
except ImportError as exc:
    raise RuntimeError(
        "pynput is required for keyboard control. Install it with "
        "`python3 -m pip install pynput`."
    ) from exc


def resolve_port():
    port = os.getenv("PORT")
    if port:
        return port
    byid = glob.glob("/dev/serial/by-id/*")
    acm = glob.glob("/dev/ttyACM*")
    usb = glob.glob("/dev/ttyUSB*")
    candidates = byid or acm or usb
    if not candidates:
        raise RuntimeError(
            "No serial device found. Set PORT env var or connect your board."
        )
    return candidates[0]


PORT = resolve_port()
BAUD = 115200
PROBA_THRESHOLD = float(os.getenv("PROBA_THRESHOLD", "0.65"))  # minimum confidence
WIN = 120          # samples per window (~1.2 s)
STEP = 20          # slide by 0.2 s
COOLDOWN = 1.2     # seconds to suppress new detections
votes = deque(maxlen=3)
DEBUG = os.getenv("LIVE_DEBUG", "0") not in ("0", "", "false", "False")
SEND_KEYS = os.getenv("SEND_KEYS", "1") not in ("0", "", "false", "False")
ACCESSIBILITY_MODE = os.getenv("ACCESSIBILITY_MODE", "0") not in (
    "0",
    "",
    "false",
    "False",
)
KEYBOARD = Controller() if SEND_KEYS else None
GESTURE_TO_KEY = {
    "left": Key.left,
    "right": Key.right,
    "up": Key.up,
    "down": Key.down,
}
GESTURE_TO_SIGNAL = {
    "left": "Water needed, please.",
    "right": "Need help repositioning.",
    "up": "Need to sit up / stretch.",
    "down": "Require urgent assistance.",
}
signal_queue = SimpleQueue()


def read_sample(ser):
    try:
        line = ser.readline().decode("utf-8", "ignore").strip()
        if not line or line.startswith("#") or "ERR" in line:
            return None
        return list(map(float, line.split(",")))
    except Exception:
        return None


def features(buf):
    window = np.array(buf)  # (T,6)
    feats = []
    for idx in range(6):
        axis = window[:, idx]
        feats += [
            axis.mean(),
            axis.std(),
            axis.min(),
            axis.max(),
            np.sum(np.abs(np.diff(axis))),
            np.sum(axis ** 2) / len(axis),
        ]
    return np.array(feats).reshape(1, -1)


model = joblib.load("gesture_model.joblib")
DETECTABLE = {label for label in model.classes_ if label != "idle"}


def start_signal_ui():
    try:
        import tkinter as tk
    except ImportError:
        print("Accessibility UI requested but tkinter is unavailable.")
        return

    def ui_loop():
        root = tk.Tk()
        root.title("Gesture Signals")
        root.geometry("420x160")
        root.configure(bg="#111")

        title = tk.Label(
            root,
            text="Assistance Signals",
            font=("Helvetica", 16, "bold"),
            fg="#0ff",
            bg="#111",
        )
        title.pack(pady=(12, 4))

        status_var = tk.StringVar(value="Waiting for gesture...")
        status = tk.Label(
            root,
            textvariable=status_var,
            font=("Helvetica", 18),
            wraplength=360,
            fg="#fff",
            bg="#111",
        )
        status.pack(pady=8, padx=12)

        hint = tk.Label(
            root,
            text="Detected gestures update this panel.\nClose window to exit.",
            font=("Helvetica", 10),
            fg="#aaa",
            bg="#111",
        )
        hint.pack(pady=(0, 8))

        def poll_queue():
            updated = False
            while True:
                try:
                    message = signal_queue.get_nowait()
                    status_var.set(message)
                    updated = True
                except Empty:
                    break
            if updated and DEBUG:
                print(f"[UI] {status_var.get()}")
            root.after(120, poll_queue)

        root.after(120, poll_queue)
        root.mainloop()

    thread = threading.Thread(target=ui_loop, daemon=True)
    thread.start()


if ACCESSIBILITY_MODE:
    print("Accessibility mode: ON (signals panel active)")
    start_signal_ui()

ser = serial.Serial(PORT, BAUD, timeout=1)
time.sleep(2.0)
buf = []
cooldown = 0.0
last_time = time.time()

print("Live inference ready. Gestures detected:", ", ".join(sorted(DETECTABLE)))
while True:
    now = time.time()
    cooldown = max(0.0, cooldown - (now - last_time))
    last_time = now

    sample = read_sample(ser)
    if not sample:
        continue
    buf.append(sample)

    if len(buf) < WIN:
        continue

    X = features(buf[-WIN:])
    pred = model.predict(X)[0]

    proba = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        idx = int(np.where(model.classes_ == pred)[0][0])
        proba = float(probs[idx])

    votes.append(pred)
    if DEBUG:
        print(
            f"pred={pred} proba={proba if proba is not None else 'n/a'} "
            f"votes={list(votes)} cooldown={cooldown:.2f}"
        )
    if len(votes) == votes.maxlen:
        counts = Counter(votes)
        majority, majority_count = counts.most_common(1)[0]
        if (
            majority in DETECTABLE
            and majority_count >= 2
            and cooldown <= 0.0
            and (proba is None or proba >= PROBA_THRESHOLD)
        ):
            print(f"Detected: {majority}")
            if SEND_KEYS:
                key = GESTURE_TO_KEY.get(majority)
                if key is not None:
                    KEYBOARD.press(key)
                    KEYBOARD.release(key)
                elif DEBUG:
                    print(f"No key binding for gesture '{majority}'")
            if ACCESSIBILITY_MODE:
                signal = GESTURE_TO_SIGNAL.get(majority)
                if signal:
                    signal_queue.put(signal)
                elif DEBUG:
                    print(f"No signal mapping for gesture '{majority}'")
            cooldown = COOLDOWN
            buf.clear()
            votes.clear()
            continue

    buf = buf[STEP:]

# Gesture → Accessibility message (used when ACCESSIBILITY_MODE=1)
#   left  → "Water needed, please."
#   right → "Need help repositioning."
#   up    → "Need to sit up / stretch."
#   down  → "Require urgent assistance."
