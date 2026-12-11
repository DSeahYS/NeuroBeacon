# Project Concept: NeuroBeacon

A Sub-$100 Wireless ICU "Protected Rest & Silent Call" Bedside System Powered by Meta's Universal Brain Model

NeuroBeacon is a two-node DIY hardware + foundation-model prototype designed for hospital wards and ICUs. A lightweight, battery-powered 2-channel forehead EEG patch streams live neural activity over Wi-Fi to Meta's frozen `universal-brain-xtiny` encoder, which drives a physical Hallway/Bedside Status Beacon (an ESP32 with an RGB LED ring, OLED display, and soft alert buzzer).

Using one unified hardware rig and one frozen UBM backbone with two tiny linear heads, it solves two intertwined bedside problems without making unauthorized medical diagnostic claims:

- **Mode A — Protected Rest Guard (Doorway Beacon):** Continuously tracks whether a patient is Awake vs. Asleep in real time. A hallway LED ring glows Amber/Blue during active sleep so nurses know to batch non-urgent checks (routine vitals, blood draws, room lights) and switches to Soft Green when the patient wakes naturally.
- **Mode B — Silent Call (Hands-Free Nurse Alert):** When an awake, intubated, or immobilized patient cannot speak or reach a call bell, sustaining a simple calibrated mental state for ~10 seconds triggers a Pulsing Cyan nurse-call beacon and bedside alert—with zero physical movement required.

## 1. Clinical Research & Problem Justification

Hospital ICUs face a dual human-factors crisis documented extensively in critical care literature:

### The "Voiceless Patient" Crisis
- Modern ICUs use lighter sedation protocols, leaving more mechanically ventilated patients conscious while temporarily unable to speak due to endotracheal tubes or tracheostomies.
- In the multi-ICU SPEACS-2 observational cohort (n = 2,671 mechanically ventilated patients; Happ et al.), 53.9% of ventilated patients were awake, alert, and met basic communication criteria—meaning over half could benefit from assistive communication tools.
- Clinical studies link inability to communicate directly to feelings of helplessness (r_s = 0.43, p = 0.028) and severe psychological distress; in ICU patient surveys, roughly 80% report extreme communication difficulty, fear, or anger, which also correlates with elevated ventilator strain.

### Sleep Fragmentation & ICU Delirium
- ICU patients experience 40 to 60 care interruptions per night (routine vital signs, phlebotomy, alarms, and overhead lighting), resulting in ~41 fragmented sleep bouts per 24 hours averaging just 15 minutes each (Freedman et al.).
- Severe sleep disruption is closely tied to ICU delirium, which has a pooled prevalence of 31% across mixed ICUs (Krewulak et al.) and reaches 75% to 80% in neuroscience and mechanically ventilated ICUs.
- Why existing hospital tools fail here: Full clinical polysomnography takes 30–45 minutes to wire up and tangles with ventilator lines, while cheap wrist actigraphy systematically overestimates sleep in ICUs because bedridden, awake patients lie completely motionless.

## 2. Why Meta's Universal Brain Model? (Defending Against "Why Not Just FFT?")

Every hackathon judge will ask why you need a foundation model instead of a 10-line alpha-band FFT threshold. UBM directly solves four bottlenecks that break traditional hospital EEG scripts:

1. **Montage-Agnostic Placement (3D MNI305 Tokenization):** Hospital patients have bandages, surgical dressings, central lines, and head trauma that prevent fixed electrode layouts. Because UBM encodes every channel's exact 3D anatomical coordinates (MNI305), a nurse can stick two electrodes wherever clean skin exists (Fp1/Fp2 on the forehead, F3/F4, or O1/O2), update two channel labels in software, and keep using the same frozen encoder.
2. **Cross-Patient Generalization Without Heavy Retraining:** Hand-tuned spectral cutoffs break across patients because baseline alpha/delta power varies wildly with age, fatigue, and hospital medications. Pretrained on 113,000 hours across 35,000+ participants, UBM's summary representations provide patient-invariant features that only need a millisecond scikit-learn linear head.
3. **Proven Sleep-Staging Strength:** In Meta's December 2026 NeuralBench evaluation, sleep staging is one of UBM's strongest tasks (79% balanced accuracy vs. 69% baseline)—far stronger than motor-imagery BCI decoding, where UBM does not hold top rank. Designing around sleep/arousal states plays directly to the paper's empirical sweet spot.
4. **Built-In Noise Resilience & Multi-Modal Future:** UBM's 75% masked reconstruction pretraining teaches it to recover clean neural state from sparse, noisy channels (critical in electrically noisy hospital rooms). Furthermore, because UBM natively fuses EEG + fNIRS, the exact same software pipeline upgrades cleanly to commercial ICU forehead cerebral-oximetry/NIRS patches later.

## 3. Hardware Architecture & ~$82 DIY BOM

The system splits into two untethered wireless ESP32 nodes so the patient is never physically connected to wall power.

Fp1 and Fp2 sit directly on the hairless forehead above each eyebrow, making them ideal for rapid 30-second hospital application and clean gel contact (with reference/ground electrodes behind the ears on the mastoids). To demo visual/eyes-closed alpha decoding during judging, swap the exact same two leads to O1 and O2 at the back of the head and change two strings in software.

### Complete Bill of Materials

| Subsystem | Component | Qty | Est. Cost (USD) | Engineering Role |
|---|---|---:|---:|---|
| Patient Node (Headband) | BioAmp EXG Pill (2025 Ed., 2-pack w/ cables) | 1 pack (2 boards) | ~$69 | High-impedance (10^12 ohm) microvolt EEG analog front-end; rejects DC drift. |
| Patient Node | ESP32 DevKit (Wi-Fi) | 1 | ~$6 | Hardware-timed 200 Hz ADC sampling + UDP packet streaming. |
| Patient Node | 3.7V 500mAh LiPo + TP4056 charger | 1 | ~$5 | Strictly battery-powered operation for patient safety and low 50 Hz hum. |
| Patient Node | Ag/AgCl Disposable Snap Gel Electrodes (50-pack) | 1 | ~$6 | Wet gel contact drops skin impedance below 20 kOhm cleanly. |
| Optional Upgrade | ADS1115 16-bit I2C ADC breakout | 1 | ~$2 | Optional cleaner voltage resolution than ESP32's native 12-bit ADC. |
| Hallway Beacon Node | Second ESP32 DevKit | 1 | ~$6 | Receives JSON state commands from laptop over local Wi-Fi. |
| Hallway Beacon Node | 12-LED WS2812B NeoPixel Ring + 0.96" OLED + Piezo | 1 set | ~$7 | Ambient doorway rest-status light, patient state readout, soft call chime. |
| **Total** | | | **~$82–$101** | *(Or swap BioAmp + ESP32 #1 for an all-in-one $99 NPG Lite to skip soldering.)* |

## 4. End-to-End Signal & Software Pipeline

### Stage 1: Acquisition (Patient ESP32)
- Hardware timer fires strictly every 5 ms (200 Hz)—matching UBM's exact EEG pretraining rate with zero resampling drift.
- Packs 20 samples (100 ms chunks) of `(timestamp_ms, ch1_raw, ch2_raw)` into a lightweight binary UDP datagram sent to the local laptop/edge PC.

### Stage 2: Signal Conditioning & Spatial Tagging (Python Edge Server)
- Maintains a 1,600-sample (8.0-second) rolling ring buffer, stepping forward every 1.0 to 2.0 seconds.
- Applies UBM's exact pretraining preprocessing via MNE-Python / SciPy:
  - Band-pass filter: 0.1–75 Hz (4th-order zero-phase Butterworth).
  - Mains notch filter: 50 Hz (standard across Singapore/Asia/Europe; toggle to 60 Hz for North America).
  - Artifact Rejection Gate: Checks peak-to-peak amplitude and flatline variance—if an electrode pops off or the wearer shakes their head violently, flag `SIGNAL_LOOSE` on the Beacon instead of feeding garbage into UBM.
  - Normalization: Per-channel robust scaling (median/IQR) clipped to ±20.
  - 3D Spatial Coordinates: MNI305 metre coordinates for Fp1 and Fp2 (or F3/F4, O1/O2, Fpz/Pz).

### Stage 3: Dual-Head Inference on Frozen UBM
- Loads `facebook/universal-brain-xtiny` (1.6M encoder parameters; total footprint fits comfortably in laptop RAM and runs on CPU in ~150–400 ms per 8-second window).
- Extracts pooled embeddings once per sliding step.
- Feeds that single embedding vector simultaneously into two ultra-fast scikit-learn LogisticRegression heads:
  - **Head 1 — Rest vs. Awake (Zero-Shot Pre-Fitted):** Trained offline before the hackathon on public Sleep-EDF (PhysioNet) 2-channel recordings mapped into UBM embeddings. Outputs P(Asleep) smoothed over a 30-second exponential moving average (EMA).
  - **Head 2 — Silent Call Intent (2-Minute Bedside Calibration):** Only active when Head 1 confirms Awake. Calibrated live on the wearer in 2 minutes (60 s "Calm Rest" vs. 60 s "Sustained Mental Arithmetic / Focused Effort").
  - **False-Alarm Latch:** Triggers the physical Nurse Call Beacon only if P(Call Intent) exceeds 0.80 across 2 consecutive sliding windows.

### Stage 4: Physical Beacon & Nurse Dashboard
- Edge server pushes compact JSON (`{"mode": "PROTECTED_REST", "confidence": 0.87, "signal_ok": true}`) via UDP to the Hallway ESP32 Beacon and via WebSockets to a React Ward Dashboard showing:
  - Live 2-channel scrolling EEG traces + electrode contact quality indicator.
  - Live UBM state probability timeline + 2D brain-state projection.
  - One-click Live Hardware / Clinical Overnight Replay Toggle.

## 5. Honest Engineering Expectations & Reality Check

- **Inference Speed (CPU):** ~150–400 ms per 8 s window (`xtiny`).
- **Mode A: Awake vs. Sleep (Sleep-EDF Replay):** ~72%–80%+ balanced accuracy.
- **Mode B: Live 2-Ch "Silent Call" (Calibrated):** ~75%–88% binary accuracy; false-alarm rate under 5% gated by 2-window confirmation.
- **Trigger Latency (Silent Call):** ~10–12 seconds (bounded by 8-second window + 2-window confirmation latch).
- **Electrode Setup Time:** Under 60 seconds.

### What Will NOT Work (Be Transparent With Judges)
- No arbitrary thought or word decoding. Frame Mode B honestly as a binary/tiered hands-free call switch, not telepathy.
- No live sleep demo on stage. Demo Mode B live on a teammate's head, then flip the Clinical Replay Switch to stream a real de-identified PhysioNet overnight EEG recording through the exact same UBM model and physical ESP32 hallway beacon at 60x speed.
- ESP32 ADC noise & hospital RF: Twist electrode leads, keep analog wires under 10 cm, expect forehead EMG leakage into high frequencies.

## 6. Regulatory, Licensing & Safety Positioning

- **Non-Diagnostic Framing (Respecting Meta's Policy):** Meta's model card flags clinical diagnosis, medical monitoring, and individual treatment decisions as out of scope, and weights are licensed CC BY-NC 4.0 (non-commercial research). Position NeuroBeacon strictly as an open-source research prototype for assistive comfort and nursing workflow support.
- **Electrical Patient Safety (IEC 60601-1 Principle):** Running the Patient ESP32 purely on an isolated 3.7V LiPo battery with wireless Wi-Fi telemetry achieves inherent galvanic isolation between the wearer and AC mains.
- **Edge Privacy by Design:** Raw brainwaves never leave the bedside edge device—only anonymized room-level status transmits to the hallway beacon.
