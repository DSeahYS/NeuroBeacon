# NeuroBeacon

Wireless two-node EEG prototype for assistive ICU workflow support ("Protected Rest" and "Silent Call"), powered by Meta's frozen Universal Brain Model (`universal-brain-xtiny`).

NeuroBeacon pairs a battery-powered 2-channel forehead EEG node with an edge inference pipeline and a hallway status beacon. A single frozen UBM backbone feeds two linear classification heads: an offline-trained Rest vs. Awake head (`RestHead`) and a 2-minute bedside-calibrated Silent Call head (`SilentCallHead`).

## System Overview

- **Protected Rest (Mode A):** Tracks awake vs. sleep probability continuously across an 8.0 s sliding EEG window smoothed with an exponential moving average (`EMA_ALPHA = 0.0645`, enter threshold `0.55`, exit threshold `0.45`). Signals sleeping vs. awake status to the hallway beacon so staff can batch routine non-urgent checks.
- **Silent Call (Mode B):** Active only while the patient is awake and `SilentCallHead` is calibrated. Sustaining a calibrated mental effort state (`p_call > 0.80`) across 2 consecutive sliding windows latches `CALL_ASSIST`, triggering a pulsing cyan beacon and soft 2-tone chime until cleared (`p_call < 0.50`) or acknowledged.
- **Artifact & Signal Gating:** Every 8.0 s window (`1,600` samples at `200 Hz`) passes flatline (`std < 0.5 uV`), saturation (`peak-to-peak > 500 uV`), and finite-value checks (`check_artifacts`) before entering UBM. Invalid signals immediately emit `SIGNAL_LOOSE` and reset the call latch.
- **Montage-Agnostic Spatial Tagging:** Channel pairs (`Fp1/Fp2`, `F3/F4`, `O1/O2`, `Fpz/Pz`, or any standard 10-20 label) map to 3D MNI305 coordinates in metres via `src/neurobeacon/signal/montage.py`.

## Live Walkthrough

Captured directly from the live FastAPI + `universal-brain-xtiny` edge server driving the vanta-black ward dashboard (`http://127.0.0.1:8000`) across all six operational stages.

### 1. Awake Baseline (`Fp1/Fp2` Forehead Montage)
Virtual patient streaming 200 Hz calm-rest EEG over packed 96-byte UDP packets (`NB01`). `universal-brain-xtiny` runs in ~4 ms per 8.0 s window, keeping the hallway LED ring Soft Green (`AWAKE`) and plotting the live 2D PCA state.

![Awake Baseline](docs/screenshots/01-awake-baseline.png)

### 2. Mode B Bedside Calibration (2-Phase Linear Head)
Guided calibration collects frozen UBM register embeddings during Phase 1 (`Calm Rest`) and Phase 2 (`Focused Mental Effort`), then runs stratified cross-validation and fits `SilentCallHead`.

![Mode B Calibration](docs/screenshots/02-calibration-mode-b.png)

### 3. Silent Call Trigger (`CALL_ASSIST`, 2-Window Confirmation Latch)
Sustaining calibrated mental effort pushes `P(Call)` to `1.00` (`95%` CV accuracy). Two consecutive windows above `0.80` (`[1/2] [2/2]`) latch `CALL_ASSIST`, illuminating the Pulsing Cyan ring and enabling the nurse `Acknowledge Call` control.

![Silent Call Assist](docs/screenshots/03-silent-call-assist.png)

### 4. Electrode Lead-Off Fault Detection (`SIGNAL_LOOSE`)
Injecting a lead-off flatline (`0.1 uV` p2p) immediately trips `check_artifacts()`. The beacon switches to blinking Crimson (`SIGNAL_LOOSE`), clears any call latch, and preserves the Mode A sleep EMA from corruption.

![Artifact Gate Signal Loose](docs/screenshots/04-artifact-signal-loose.png)

### 5. Live Montage Hot-Swap (`O1/O2` Occipital Placement)
Switching the spatial preset to `O1/O2` updates the MNI305 coordinates passed to UBM (`(-29.4, -112.4, +8.8) mm` and `(+29.8, -112.2, +8.8) mm`) on the fly with zero retraining or server restart.

![Montage Hot-Swap O1/O2](docs/screenshots/05-montage-hotswap-o1-o2.png)

### 6. Protected Rest Mode on 60x Sleep-EDF Overnight Replay (`SC4001E0`)
Streaming a real PhysioNet Sleep-EDF night (`SC4001E0`, `Fpz/Pz`) at 60x speed advances into ground-truth stage `N3`. `P(Asleep)` EMA climbs to `0.71` past the `0.45-0.55` hysteresis band, driving the 2D trajectory into the orange Sleep cluster and lighting the Amber/Cobalt `PROTECTED_REST` beacon.

![Overnight Replay Protected Rest](docs/screenshots/06-overnight-protected-rest.png)

## Architecture

```text
+-----------------------------------+        +-----------------------------------+
|      Patient Node (ESP32 #1)      |        |   Hardware-Free Virtual Twin      |
|  BioAmp EXG Pill x2 + 3.7V LiPo   |        |  Synthetic EEG or Sleep-EDF .npz  |
|  200 Hz hw timer (5,000 us tick)  |        |  pack_patient_frame() @ 200 Hz    |
+-----------------+-----------------+        +-----------------+-----------------+
                  |                                            |
                  |   96-byte packed "NB01" UDP frame          |
                  |   port 5005 (20 interleaved samples/100ms) |
                  +---------------------+----------------------+
                                        |
                                        v
+------------------------------------------------------------------------------+
|                         Python Edge Server (Port 8000)                       |
|                                                                              |
|  UDP Ingest (:5005) -> EEGRingBuffer (1,600 samples / 8.0 s)                 |
|    -> check_artifacts() -> bandpass 0.1-75 Hz + 50/60 Hz notch + IQR scale   |
|    -> MNI305 coords -> Frozen UBMEncoder (universal-brain-xtiny)             |
|    -> RestHead (EMA hysteresis) + SilentCallHead (2-window latch)            |
|    -> NeuroBeaconStateMachine -> BeaconCommand JSON                          |
+----------------------+---------------------------------+---------------------+
                       |                                 |
                       | WebSocket / REST                | JSON UDP datagram
                       | (:8000)                         | (:5006)
                       v                                 v
+-----------------------------------+    +-------------------------------------+
|   React Ward Dashboard            |    |    Hallway Beacon Node (ESP32 #2)   |
|   (dashboard/, vanta-black UI)    |    |  12-LED WS2812B Ring + SSD1306 OLED |
|   Live 2-ch EEG, UBM 2D PCA plot, |    |  + Piezo Chime + 10s Link Watchdog  |
|   Calibration & Replay Controls   |    +-------------------------------------+
+-----------------------------------+
```

## Repository Structure

```text
NeuroBeacon/
├── firmware/
│   ├── patient_node/
│   │   ├── config.h.example         # Wi-Fi, edge IP, GPIO pins, ADC/gain config
│   │   └── patient_node.ino         # 200 Hz hardware-timer acquisition & NB01 UDP TX
│   └── hallway_beacon/
│       ├── config.h.example         # Wi-Fi, UDP 5006, NeoPixel/OLED/Piezo pins
│       └── hallway_beacon.ino       # JSON UDP RX, NeoPixel animations, OLED, chime
├── src/neurobeacon/
│   ├── config.py                    # Ports (5005/5006/8000), thresholds, RuntimeConfig
│   ├── protocol.py                  # NB01 binary frame & BeaconCommand JSON schema
│   ├── signal/                      # Montage MNI305 coords, filtering, EEGRingBuffer
│   ├── model/                       # UBMEncoder, RestHead, SilentCallHead, state machine
│   └── training/                    # Sleep-EDF ingestion, FFT baseline, artifact builder
├── tests/                           # Unit and integration tests
├── models/                          # Trained joblib heads, benchmark JSON, replay .npz
├── dashboard/                       # React vanta-black ward dashboard (Vite/Node)
└── docs/
    ├── brief.md                     # System design brief and hardware notes
    └── screenshots/                 # Live 6-stage dashboard walkthrough PNGs
```

## Local Software Quickstart

Prerequisites: Python `3.12` (`>=3.12,<3.13`), [`uv`](https://docs.astral.sh/uv/), and Node.js 20+ (for `dashboard/`).

### 1. Install Dependencies and Run Tests

```bash
uv sync
uv run pytest
```

### 2. Train Rest Head and Generate Sleep-EDF Benchmark Artifacts

Downloads PhysioNet Sleep-EDF subjects via MNE, extracts balanced clean 8.0 s windows, evaluates UBM (`registers` and `tokens`) against a Welch FFT spectral baseline using `GroupKFold`, and writes artifacts to `models/`:

```bash
uv run python -m neurobeacon.training.sleep_edf --subjects 8 --model-size xtiny --output-dir models
```

Generated outputs:
- `models/rest_head_xtiny.joblib` (fitted `RestHead` + `BrainStateProjector` metadata)
- `models/sleep_edf_benchmark.json` (UBM vs. FFT and cross-montage `Fp1/Fp2` CV metrics)
- `models/overnight_replay_subject.npz` (quantized `0.1 uV/LSB`, `200 Hz` overnight recording for replay)

### 3. Run the Edge Server (FastAPI) and Ward Dashboard (React)

1. Start the FastAPI backend on port `8000` (listens for patient EEG packets on UDP `5005` and emits beacon commands to `beacon_host:5006`, configured via `RuntimeConfig` in `src/neurobeacon/config.py`).
2. Start the vanta-black React ward dashboard:

```bash
cd dashboard
npm install
npm run dev
```

Open the local Vite dev URL (typically `http://localhost:5173`) while the FastAPI backend runs on `http://localhost:8000`.

## Hardware-Free Virtual Twin Mode

You can run and test the entire NeuroBeacon pipeline on a single laptop with no ESP32 hardware connected:

1. Generate the overnight replay artifact (`models/overnight_replay_subject.npz`) using the Sleep-EDF training command above, or use synthetic 2-channel `200 Hz` EEG frames packed via `pack_patient_frame()` in `src/neurobeacon/protocol.py`.
2. Stream 96-byte `NB01` frames to localhost `127.0.0.1:5005` (matching `UDP_INGEST_PORT`) at `20` samples per `100 ms` (or accelerated replay speed in virtual twin / overnight replay mode).
3. Keep `RuntimeConfig.beacon_host` set to `127.0.0.1` and `beacon_port` set to `5006` (`UDP_BEACON_PORT`).
4. Inspect live state transitions, EEG traces, 2D PCA embeddings, and Silent Call calibration in the React dashboard (`localhost:8000` WebSocket stream), or listen directly on UDP port `5006` to verify emitted `BeaconCommand` JSON payloads.
5. Toggle `notch_hz` (`50.0` vs `60.0` Hz) or `apply_both_notches` and preset montages (`Fp1/Fp2`, `F3/F4`, `O1/O2`, `Fpz/Pz`) from runtime settings.

## ESP32 Hardware, Wiring, and Flashing Guide

### Bill of Materials Summary (~$82 to $101 USD)

| Node | Component | Qty | Est. Cost | Role |
|---|---|---:|---:|---|
| Patient | BioAmp EXG Pill (2025 Ed., 2-pack w/ cables) | 1 pack | ~$69 | High-impedance EEG analog front-end (~1000x gain) |
| Patient | ESP32 DevKit | 1 | ~$6 | 200 Hz hardware-timer ADC capture + Wi-Fi UDP TX |
| Patient | 3.7V 500 mAh LiPo + TP4056 charger + 2x 100k resistors | 1 set | ~$5 | Battery-only power isolation + battery sense divider |
| Patient | Ag/AgCl disposable snap gel electrodes (50-pack) | 1 | ~$6 | Forehead (`Fp1`/`Fp2`) and mastoid ref/ground contact |
| Patient (opt.) | ADS1115 16-bit I2C ADC breakout | 1 | ~$2 | Optional 16-bit ADC upgrade (`USE_ADS1115 1`) |
| Beacon | ESP32 DevKit | 1 | ~$6 | Wi-Fi UDP RX on port 5006 + visual/audio driver |
| Beacon | 12-LED WS2812B NeoPixel ring + 0.96" SSD1306 OLED + Piezo | 1 set | ~$7 | Hallway status ring, 128x64 readout, call chime |

### Patient Node Pinout (`firmware/patient_node`)

Keep analog leads twisted and under 10 cm to limit 50/60 Hz pickup. All analog channels use **ADC1** pins because ESP32 ADC2 pins cannot operate concurrently with Wi-Fi.

| Signal | ESP32 Pin | Notes |
|---|---|---|
| BioAmp CH1 (`Fp1`) analog out | `GPIO 34` | `BIOAMP_CH1_PIN` (ADC1_CH6, input only) |
| BioAmp CH2 (`Fp2`) analog out | `GPIO 35` | `BIOAMP_CH2_PIN` (ADC1_CH7, input only) |
| Battery voltage divider mid-point | `GPIO 32` | `BATTERY_ADC_PIN` (100k/100k divider across 3.7V LiPo) |
| Optional ADS1115 SDA / SCL | `GPIO 21` / `GPIO 22` | Used only when `USE_ADS1115 1` (`0x48`, 860 SPS) |
| BioAmp VCC / GND | `3V3` / `GND` | Shared 3.3V battery-regulated rail |

### Hallway Beacon Pinout (`firmware/hallway_beacon`)

| Signal | ESP32 Pin | Notes |
|---|---|---|
| WS2812B NeoPixel Data In | `GPIO 13` | `NEOPIXEL_PIN` (12 LEDs, add 330 ohm series resistor on DIN) |
| Passive Piezo Buzzer (+) | `GPIO 25` | `PIEZO_PIN` (driven via `tone()` / `noTone()`) |
| SSD1306 OLED SDA | `GPIO 21` | `OLED_SDA` (I2C address `0x3C`, 128x64) |
| SSD1306 OLED SCL | `GPIO 22` | `OLED_SCL` |

### Required Arduino Core and Libraries

Both sketches support **Arduino-ESP32 core 2.x (`>= 2.0.2`) and 3.x** (`hw_timer_t` / `timerBegin` signatures are selected automatically via `ESP_ARDUINO_VERSION_MAJOR`).

- **Patient Node (`firmware/patient_node/patient_node.ino`):**
  - Built-in: `WiFi`, `WiFiUdp`, `Wire` (if `USE_ADS1115 == 1`)
  - Library Manager (only if `USE_ADS1115 == 1`): `Adafruit ADS1X15` (`>= 2.4.0`, plus `Adafruit BusIO`)
- **Hallway Beacon (`firmware/hallway_beacon/hallway_beacon.ino`):**
  - Built-in: `WiFi`, `WiFiUdp`, `Wire`
  - Library Manager: `ArduinoJson` (`>= 7.0.0`, `JsonDocument`), `Adafruit NeoPixel`, `Adafruit SSD1306`, `Adafruit GFX Library`

### Flashing Steps

1. Copy each `config.h.example` to `config.h`:
   ```bash
   cp firmware/patient_node/config.h.example firmware/patient_node/config.h
   cp firmware/hallway_beacon/config.h.example firmware/hallway_beacon/config.h
   ```
2. Edit both `config.h` files with your Wi-Fi `WIFI_SSID`, `WIFI_PASSWORD`, and (on the Patient Node) your edge laptop's LAN IP (`EDGE_SERVER_IP`).
3. Calibrate `ADC_TO_UV_X10` if your BioAmp gain differs from 1000x (`ADC_TO_UV_X10 = 10000.0 / gain`).
4. Select your ESP32 board (`ESP32 Dev Module`) in Arduino IDE or `arduino-cli`, install the libraries above, and flash each sketch to its respective ESP32.
5. **Disconnect the Patient Node from USB before attaching electrodes to a person.** Power it exclusively from the 3.7V LiPo battery during wear.

### Wire Protocol Specification

#### 1. Patient Node -> Edge Server (UDP Port `5005`, 96 Bytes, Little-Endian Packed)

Matches `PATIENT_FRAME_STRUCT = struct.Struct("<4sIIHBB40h")` in `src/neurobeacon/protocol.py`:

| Offset | Size | C Field | Type | Description |
|---:|---:|---|---|---|
| `0` | `4` | `magic[4]` | `char[4]` | ASCII `"NB01"` |
| `4` | `4` | `seq` | `uint32_t` | Monotonically increasing frame sequence number |
| `8` | `4` | `timestamp_ms` | `uint32_t` | `millis()` at first sample in frame |
| `12` | `2` | `sample_rate_hz` | `uint16_t` | `200` |
| `14` | `1` | `n_samples` | `uint8_t` | `20` (100 ms per UDP datagram) |
| `15` | `1` | `flags` | `uint8_t` | Bit 0: `1` = ADS1115 16-bit, `0` = ESP32 12-bit ADC; Bit 1: low battery (`< 3.4 V`) |
| `16` | `80` | `samples[40]` | `int16_t[40]` | Interleaved pairs `[ch1_0, ch2_0, ..., ch1_19, ch2_19]`, `0.1 uV/LSB` |

#### 2. Edge Server -> Hallway Beacon (UDP Port `5006`, JSON)

```json
{
  "mode": "PROTECTED_REST",
  "confidence": 0.87,
  "p_asleep": 0.87,
  "p_call": 0.04,
  "signal_ok": true,
  "montage": ["Fp1", "Fp2"],
  "latch_count": 0,
  "calibrated": false,
  "seq": 42,
  "ts_ms": 1733900000000
}
```

| Mode / Condition | NeoPixel Ring (12 LEDs) | OLED Banner & Prompt | Piezo Chime |
|---|---|---|---|
| `PROTECTED_REST` | Gentle Amber/Blue breathing glow | `PROT REST`, conf %, montage, batch checks | Off |
| `AWAKE` | Steady Soft Green | `AWAKE`, conf %, montage, safe for entry | Off |
| `CALL_ASSIST` | Pulsing Cyan | `CALL NURSE`, conf %, attend bedside | Soft 2-tone chime on entry + 8 s reminder |
| `SIGNAL_LOOSE` | Blinking Crimson Red | `SIG LOOSE`, check forehead leads | Off |
| `CALIBRATING` | Rotating Violet chase | `CALIBRATE`, hold calm/effort | Off |
| No UDP > `10,000 ms` | Dim blinking Yellow | `LINK LOST`, check edge stream | Off |

## Sleep-EDF Benchmark (`models/sleep_edf_benchmark.json`)

Run `.venv\Scripts\python.exe -m neurobeacon.training.sleep_edf --subjects 3 --model-size xtiny --output-dir models` (or `--subjects 8` for more subjects) to populate `models/sleep_edf_benchmark.json` with subject-grouped cross-validation (`GroupKFold`, zero patient leakage) results. Measured on 3 PhysioNet Sleep-EDF subjects (`SC4001E0`, `SC4011E0`, `SC4021E0`; 720 balanced 8-second windows; single-window `universal-brain-xtiny` CPU latency 3.1 ms):

| Pipeline | Representation / Features | Balanced Accuracy | ROC AUC | Wake Recall | Sleep Recall |
|---|---|---:|---:|---:|---:|
| `ubm_registers` (`universal-brain-xtiny`, Fpz/Pz) | `registers` (512-dim) | **90.7%** | **0.977** | 85.0% | 96.4% |
| `ubm_tokens` (`universal-brain-xtiny`, Fpz/Pz) | `tokens` (128-dim mean) | **91.3%** | **0.978** | 86.4% | 96.1% |
| `fft_baseline` (Welch spectral features) | 28-dim log/rel/ratio bands | 88.6% | 0.957 | 81.9% | 95.3% |
| `cross_montage_fp1_fp2` (train Fpz/Pz, eval Fp1/Fp2) | `registers` (512-dim) | 66.7% | 0.769 | 50.8% | 82.5% |

## Safety, Ethics, and Licensing

- **Non-Diagnostic Research Prototype:** NeuroBeacon is an open-source research prototype for assistive comfort and nursing workflow exploration. It is not a medical device and is not intended, validated, or cleared for clinical diagnosis, physiological monitoring, life-safety alarming, or treatment decisions.
- **Electrical Patient Safety (IEC 60601-1 Principle):** During scalp electrode contact, the Patient Node must run strictly on its isolated 3.7V LiPo battery with wireless Wi-Fi telemetry. Never attach USB data/charging cables or AC mains adapters to the Patient Node while connected to a wearer.
- **Edge-Only Raw EEG Privacy:** Raw 2-channel EEG waveforms remain inside the local edge server's memory ring buffer. Only anonymized state summaries (`BeaconCommand` JSON) are broadcast over the local network to the hallway beacon.
- **Licensing:** NeuroBeacon source code is licensed under the MIT License. Pretrained Meta Universal Brain Model weights (`facebook/universal-brain-xtiny`) are governed by Meta's CC BY-NC 4.0 license (non-commercial research use only) and Meta's model card acceptable-use restrictions.
