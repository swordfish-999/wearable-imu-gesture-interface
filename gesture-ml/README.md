# Gesture ML (UNO + MPU6050)

## 0) Wiring
VCC→5V, GND→GND, SCL→A5, SDA→A4, AD0→GND (address 0x68).

## 1) Flash streaming firmware
```bash
cd gesture-ml
pio run
pio run -t upload --upload-port /dev/ttyUSB0
pio device monitor --port /dev/ttyUSB0 --baud 115200
```

You should see lines like: `ax,ay,az,gx,gy,gz`

## 2) Install Python deps

```bash
python3 -m pip install --user -r requirements.txt
```

## 3) Collect data

```bash
python3 collect_data.py
```

Follow prompts. Produces `dataset.csv`.

## 4) Train model

```bash
python3 train_model.py
```

Saves `gesture_model.joblib`, prints accuracy and confusion matrix.

## 5) Live inference

```bash
python3 live_infer.py
```

Swipe left/right; predictions print in the terminal.

## Notes

* Keep sensor orientation fixed.
* If your port isn’t `/dev/ttyUSB0`, change it in `platformio.ini` and the Python scripts.
* If gestures are longer/shorter, change window size (100) consistently in `collect_data.py` and `live_infer.py`.
