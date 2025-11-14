import csv
import math
import os, glob
import time

import numpy as np
import serial

BAUD = 115200
SAMPLES_PER_WIN = 120       # ~1.2 s at 100 Hz
GAP_BETWEEN_WINDOWS = 4.0
ACC_NORM_BASE = 9.81
TRIGGER_DELTA = 1.2
MIN_ACTIVE_SAMPLES = 5
ARM_TIMEOUT = 10.0
LABELS = ["idle", "left", "right", "up", "down"]
LABEL_SHORTCUTS = {
    "i": "idle",
    "l": "left",
    "r": "right",
    "u": "up",
    "d": "down",
}
NUM_WINS = {"idle": 60, "left": 40, "right": 40, "up": 40, "down": 40}
DATASET_PATH = "dataset.csv"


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


def read_sample(ser):
    line = ser.readline().decode("utf-8", "ignore").strip()
    if not line or line.startswith("#") or "ERR" in line:
        return None
    try:
        return list(map(float, line.split(",")))  # ax,ay,az,gx,gy,gz
    except Exception:
        return None


def is_active(sample):
    ax, ay, az, gx, gy, gz = sample
    acc_norm = math.sqrt(ax * ax + ay * ay + az * az)
    return abs(acc_norm - ACC_NORM_BASE) > TRIGGER_DELTA


def record_label(ser, label, n_windows):
    print(f"\nCollecting {n_windows} windows for {label} (auto-trigger)...")
    time.sleep(0.8)
    for i in range(n_windows):
        ser.reset_input_buffer()

        if label != "idle":
            print("Armed: hold still, then swipe when ready")
            active_count = 0
            warn_time = time.time() + ARM_TIMEOUT
            while True:
                sample = read_sample(ser)
                if not sample:
                    if time.time() >= warn_time:
                        print("Still waiting for motion... move or press Ctrl+C to abort")
                        warn_time = time.time() + ARM_TIMEOUT
                    time.sleep(0.001)
                    continue
                if is_active(sample):
                    active_count += 1
                else:
                    active_count = 0
                if active_count >= MIN_ACTIVE_SAMPLES:
                    break
        else:
            print("Recording idle window... stay still")

        buf = []
        while len(buf) < SAMPLES_PER_WIN:
            sample = read_sample(ser)
            if sample:
                buf.append(sample)
            else:
                time.sleep(0.001)

        feats = features(buf)
        print(f"Saved {label} window {i + 1}/{n_windows}")
        yield feats
        time.sleep(GAP_BETWEEN_WINDOWS)


def features(win):
    window = np.array(win)  # (T,6)
    feats = []
    for i in range(6):
        axis = window[:, i]
        feats += [
            axis.mean(),
            axis.std(),
            axis.min(),
            axis.max(),
            np.sum(np.abs(np.diff(axis))),
            np.sum(axis ** 2) / len(axis),
        ]
    return feats  # 36 features


def next_session_id(path):
    if not os.path.exists(path):
        return 1, False
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            raise RuntimeError(
                "dataset.csv exists but is empty. Delete it to start a fresh dataset."
            )
        if "session_id" not in header:
            raise RuntimeError(
                "Existing dataset.csv does not contain a session_id column. "
                "Please migrate it or remove the file before collecting new data."
            )
        idx = header.index("session_id")
        max_id = 0
        for row in reader:
            if len(row) <= idx:
                continue
            try:
                sid = int(row[idx])
            except ValueError:
                continue
            if sid > max_id:
                max_id = sid
        return max_id + 1, True


def report_label_counts():
    if not os.path.exists(DATASET_PATH):
        print("No dataset found; collect at least one session first.")
        return
    with open(DATASET_PATH, newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        if "label" not in fieldnames:
            print("dataset.csv does not include a 'label' column.")
            return
        feature_cols = [c for c in fieldnames if c not in ("label", "session_id")]
        if not feature_cols:
            feature_cols = [c for c in fieldnames if c != "label"]
        totals = {}
        uniques = {}
        for row in reader:
            label = row.get("label")
            if not label:
                continue
            totals[label] = totals.get(label, 0) + 1
            key = tuple(row.get(col, "") for col in feature_cols)
            uniques.setdefault(label, set()).add(key)
    if not totals:
        print("dataset.csv contains no labeled rows yet.")
        return
    print("Label counts (unique / total rows):")
    for label in sorted(totals):
        unique_count = len(uniques.get(label, set()))
        print(f"  {label}: {unique_count} / {totals[label]}")


def select_labels_to_record():
    print(
        "Labels available: "
        + ", ".join(f"{key.upper()} → {value}" for key, value in LABEL_SHORTCUTS.items())
    )
    print(
        "Enter shortcuts separated by spaces/commas to choose specific labels "
        "(press Enter to record all in default order)."
    )
    while True:
        raw = input("Labels to record: ").strip().lower()
        if not raw:
            return LABELS
        tokens = [t for t in raw.replace(",", " ").split() if t]
        chosen = []
        invalid = []
        for token in tokens:
            label = LABEL_SHORTCUTS.get(token) or (token if token in LABELS else None)
            if label:
                if label not in chosen:
                    chosen.append(label)
            else:
                invalid.append(token)
        if invalid:
            print(f"Unrecognized shortcuts: {', '.join(invalid)}. Try again.")
            continue
        if not chosen:
            print("No valid labels selected. Try again.")
            continue
        missing = [label for label in chosen if label not in NUM_WINS]
        if missing:
            print(f"No window count configured for: {', '.join(missing)}.")
            continue
        return chosen


def main():
    port = resolve_port()
    print(f"Using port {port}")
    ser = serial.Serial(port, BAUD, timeout=1)
    time.sleep(2.0)
    session_id, file_exists = next_session_id(DATASET_PATH)
    print(f"Starting data collection session_id={session_id}")
    labels_to_record = select_labels_to_record()
    print("Recording labels in this order:", ", ".join(labels_to_record))
    if input("Enter 'h' to see label counts before recording (or press Enter to continue): ").strip().lower() == "h":
        report_label_counts()
    header = [f"f{i}" for i in range(36)] + ["session_id", "label"]
    mode = "a" if file_exists else "w"
    saved = 0
    try:
        with open(DATASET_PATH, mode, newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(header)
            try:
                for label in labels_to_record:
                    for feats in record_label(ser, label, NUM_WINS[label]):
                        row = list(feats) + [session_id, label]
                        writer.writerow(row)
                        f.flush()
                        saved += 1
            except KeyboardInterrupt:
                print("\nInterrupted by user. Partial session saved.")
    finally:
        ser.close()
    if saved:
        print(f"Saved {saved} rows to {DATASET_PATH}")
    else:
        print("No data saved.")


if __name__ == "__main__":
    main()
