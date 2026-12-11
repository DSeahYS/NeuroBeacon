/*
 * NeuroBeacon Patient Node Firmware (ESP32)
 *
 * Compatible with Arduino-ESP32 core 2.x (>= 2.0.0) and 3.x.
 * Built-in libraries: WiFi, WiFiUdp, Wire (only when USE_ADS1115 == 1).
 * External library (only when USE_ADS1115 == 1): Adafruit ADS1X15 (>= 2.4.0).
 *
 * Wire contract (matches src/neurobeacon/protocol.py PATIENT_FRAME_STRUCT = "<4sIIHBB40h"):
 *   96-byte little-endian packed UDP datagram sent to EDGE_SERVER_IP:5005 every 100 ms (20 samples @ 200 Hz).
 */

#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <math.h>
#include <string.h>

#if defined(__has_include)
#if !__has_include("config.h")
#error "Missing config.h: copy config.h.example to config.h and configure Wi-Fi / Edge Server IP."
#endif
#endif
#include "config.h"

#if USE_ADS1115
#include <Wire.h>
#include <Adafruit_ADS1X15.h>
#endif

static constexpr uint16_t SAMPLE_RATE_HZ = 200;
static constexpr uint8_t PACKET_SAMPLES = 20;
static constexpr uint32_t SAMPLE_PERIOD_US = 5000;
static constexpr uint8_t FLAG_ADS1115 = 0x01;
static constexpr uint8_t FLAG_LOW_BATTERY = 0x02;

typedef struct __attribute__((packed)) {
    char     magic[4];       // "NB01"
    uint32_t seq;            // monotonically increasing packet counter
    uint32_t timestamp_ms;   // millis() of first sample in packet
    uint16_t sample_rate_hz; // 200
    uint8_t  n_samples;      // 20
    uint8_t  flags;          // bit 0: 1=ADS1115 16-bit, 0=ESP32 12-bit ADC; bit 1: low battery
    int16_t  samples[40];    // 20 interleaved pairs [ch1_0, ch2_0, ch1_1, ch2_1, ...], 0.1 uV/LSB
} PatientFrame;

static_assert(sizeof(PatientFrame) == 96, "PatientFrame must be 96 bytes");

static WiFiUDP udp;
static hw_timer_t* sampleTimer = nullptr;
static volatile bool sampleDue = false;

#if USE_ADS1115
static Adafruit_ADS1115 ads;
static bool adsReady = false;
#endif

static PatientFrame txFrame;
static uint8_t sampleIdx = 0;
static uint32_t packetSeq = 0;

static float baselineMv[2] = {0.0f, 0.0f};
static bool baselineInitialized = false;

static bool udpStarted = false;
static bool lowBattery = false;
static uint32_t lastBatteryCheckMs = 0;
static uint32_t lastWifiAttemptMs = 0;

void IRAM_ATTR onSampleTimer() {
    sampleDue = true;
}

static void setupSampleTimer() {
#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
    sampleTimer = timerBegin(1000000);
    if (sampleTimer != nullptr) {
        timerAttachInterrupt(sampleTimer, &onSampleTimer);
        timerAlarm(sampleTimer, SAMPLE_PERIOD_US, true, 0);
    }
#else
    sampleTimer = timerBegin(0, 80, true);
    if (sampleTimer != nullptr) {
        timerAttachInterrupt(sampleTimer, &onSampleTimer, true);
        timerAlarmWrite(sampleTimer, SAMPLE_PERIOD_US, true);
        timerAlarmEnable(sampleTimer);
    }
#endif
    if (sampleTimer == nullptr) {
        Serial.println("ERROR: Failed to initialize 200 Hz hardware timer.");
    }
}

static void setupAdcBackend() {
    analogReadResolution(12);
    analogSetAttenuation(ADC_11db);
#if USE_ADS1115
    Wire.begin(ADS1115_SDA_PIN, ADS1115_SCL_PIN);
    Wire.setClock(400000);
    if (!ads.begin(ADS1115_I2C_ADDR, &Wire)) {
        Serial.println("ERROR: ADS1115 not detected over I2C.");
        adsReady = false;
        return;
    }
    // 860 SPS keeps two single-ended I2C reads (~2.3 ms) under the 5.0 ms sample interval.
    ads.setGain(GAIN_ONE);
    ads.setDataRate(RATE_ADS1115_860SPS);
    adsReady = true;
#endif
}

static void readBioAmpPairMv(float& ch1Mv, float& ch2Mv) {
#if USE_ADS1115
    if (!adsReady) {
        ch1Mv = 0.0f;
        ch2Mv = 0.0f;
        return;
    }
    // GAIN_ONE (+/- 4.096 V) gives 0.125 mV per ADS1115 count.
    static constexpr float ADS1115_MV_PER_LSB = 0.125f;
    ch1Mv = static_cast<float>(ads.readADC_SingleEnded(ADS1115_CH1_MUX)) * ADS1115_MV_PER_LSB;
    ch2Mv = static_cast<float>(ads.readADC_SingleEnded(ADS1115_CH2_MUX)) * ADS1115_MV_PER_LSB;
#else
    ch1Mv = static_cast<float>(analogReadMilliVolts(BIOAMP_CH1_PIN));
    ch2Mv = static_cast<float>(analogReadMilliVolts(BIOAMP_CH2_PIN));
#endif
}

static int16_t quantizeUvX10(float valueUvX10) {
    long rounded = lroundf(valueUvX10);
    if (rounded > 32767L) {
        return 32767;
    }
    if (rounded < -32768L) {
        return -32768;
    }
    return static_cast<int16_t>(rounded);
}

static void processSamplePair(float ch1Mv, float ch2Mv, int16_t& outCh1, int16_t& outCh2) {
    if (!baselineInitialized) {
        // Seed EMA at first reading to avoid a multi-second mid-rail saturation transient.
        baselineMv[0] = ch1Mv;
        baselineMv[1] = ch2Mv;
        baselineInitialized = true;
    } else {
        baselineMv[0] += BASELINE_EMA_ALPHA * (ch1Mv - baselineMv[0]);
        baselineMv[1] += BASELINE_EMA_ALPHA * (ch2Mv - baselineMv[1]);
    }
    outCh1 = quantizeUvX10((ch1Mv - baselineMv[0]) * ADC_TO_UV_X10);
    outCh2 = quantizeUvX10((ch2Mv - baselineMv[1]) * ADC_TO_UV_X10);
}

static void updateBatteryStatus(uint32_t nowMs) {
    if (nowMs - lastBatteryCheckMs < BATTERY_CHECK_MS) {
        return;
    }
    lastBatteryCheckMs = nowMs;
    uint32_t pinMv = analogReadMilliVolts(BATTERY_ADC_PIN);
    uint32_t cellMv = static_cast<uint32_t>(static_cast<float>(pinMv) * BATTERY_DIVIDER_RATIO);
    lowBattery = (cellMv < LOW_BATTERY_MV);
}

static bool maintainWiFi(uint32_t nowMs) {
    if (WiFi.status() == WL_CONNECTED) {
        if (!udpStarted) {
            udp.begin(UDP_INGEST_PORT);
            udpStarted = true;
        }
        return true;
    }
    udpStarted = false;
    if (nowMs - lastWifiAttemptMs >= WIFI_RECONNECT_MS) {
        lastWifiAttemptMs = nowMs;
        WiFi.disconnect(false);
        WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    }
    return false;
}

static void transmitFrame() {
    memcpy(txFrame.magic, "NB01", 4);
    txFrame.seq = packetSeq++;
    txFrame.sample_rate_hz = SAMPLE_RATE_HZ;
    txFrame.n_samples = PACKET_SAMPLES;
    txFrame.flags = (USE_ADS1115 ? FLAG_ADS1115 : 0x00) | (lowBattery ? FLAG_LOW_BATTERY : 0x00);

    if (WiFi.status() != WL_CONNECTED) {
        return;
    }
    if (udp.beginPacket(EDGE_SERVER_IP, UDP_INGEST_PORT) == 1) {
        udp.write(reinterpret_cast<const uint8_t*>(&txFrame), sizeof(PatientFrame));
        udp.endPacket();
    }
}

void setup() {
    Serial.begin(115200);
    WiFi.mode(WIFI_STA);
    WiFi.setSleep(false);
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    lastWifiAttemptMs = millis();

    setupAdcBackend();
    setupSampleTimer();
}

void loop() {
    uint32_t nowMs = millis();
    maintainWiFi(nowMs);
    updateBatteryStatus(nowMs);

    if (!sampleDue) {
        return;
    }
    sampleDue = false;

    float ch1Mv = 0.0f;
    float ch2Mv = 0.0f;
    readBioAmpPairMv(ch1Mv, ch2Mv);

    int16_t ch1X10 = 0;
    int16_t ch2X10 = 0;
    processSamplePair(ch1Mv, ch2Mv, ch1X10, ch2X10);

    if (sampleIdx == 0) {
        txFrame.timestamp_ms = millis();
    }
    txFrame.samples[2 * sampleIdx] = ch1X10;
    txFrame.samples[2 * sampleIdx + 1] = ch2X10;
    sampleIdx++;

    if (sampleIdx >= PACKET_SAMPLES) {
        transmitFrame();
        sampleIdx = 0;
    }
}
