/*
 * NeuroBeacon Hallway Beacon Firmware (ESP32)
 *
 * Compatible with Arduino-ESP32 core 2.x (>= 2.0.2, provides tone/noTone) and 3.x.
 * External libraries required:
 *   - ArduinoJson (>= 7.0.0, uses JsonDocument)
 *   - Adafruit NeoPixel
 *   - Adafruit SSD1306
 *   - Adafruit GFX Library
 *
 * Wire contract (UDP port 5006 JSON from Edge Server):
 *   {"mode":"PROTECTED_REST"|"AWAKE"|"CALL_ASSIST"|"SIGNAL_LOOSE"|"CALIBRATING",
 *    "confidence":0.87,"p_asleep":0.87,"p_call":0.04,"signal_ok":true,
 *    "montage":["Fp1","Fp2"],"latch_count":0,"calibrated":false,"seq":42,"ts_ms":1733900000000}
 */

#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <Wire.h>
#include <ArduinoJson.h>
#include <Adafruit_NeoPixel.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#if defined(__has_include)
#if !__has_include("config.h")
#error "Missing config.h: copy config.h.example to config.h and configure Wi-Fi."
#endif
#endif
#include "config.h"

static constexpr uint8_t MODE_STALE = 0;
static constexpr uint8_t MODE_CALIBRATING = 1;
static constexpr uint8_t MODE_AWAKE = 2;
static constexpr uint8_t MODE_PROTECTED_REST = 3;
static constexpr uint8_t MODE_CALL_ASSIST = 4;
static constexpr uint8_t MODE_SIGNAL_LOOSE = 5;

static constexpr uint8_t CHIME_IDLE = 0;
static constexpr uint8_t CHIME_TONE1 = 1;
static constexpr uint8_t CHIME_GAP = 2;
static constexpr uint8_t CHIME_TONE2 = 3;

static constexpr uint16_t CHIME_FREQ_LOW_HZ = 880;
static constexpr uint16_t CHIME_FREQ_HIGH_HZ = 1175;
static constexpr uint32_t CHIME_TONE1_MS = 120;
static constexpr uint32_t CHIME_GAP_MS = 45;
static constexpr uint32_t CHIME_TONE2_MS = 160;

static constexpr size_t UDP_RX_BUFFER_SIZE = 512;
static constexpr uint32_t LED_FRAME_MS = 30;
static constexpr uint32_t OLED_REFRESH_MS = 250;

static WiFiUDP udp;
static Adafruit_NeoPixel strip(NEOPIXEL_COUNT, NEOPIXEL_PIN, NEO_GRB + NEO_KHZ800);
static Adafruit_SSD1306 display(OLED_WIDTH, OLED_HEIGHT, &Wire, OLED_RESET_PIN);

static bool udpStarted = false;
static bool oledReady = false;
static bool oledDirty = true;

static uint8_t activeMode = MODE_STALE;
static bool hasPacket = false;
static uint32_t lastPacketMs = 0;
static uint32_t lastWifiAttemptMs = 0;
static uint32_t lastLedFrameMs = 0;
static uint32_t lastOledMs = 0;

static float stateConfidence = 0.0f;
static float statePAsleep = 0.0f;
static float statePCall = 0.0f;
static uint32_t stateSeq = 0;
static char stateMontage[16] = "Fp1/Fp2";

static uint8_t chimePhase = CHIME_IDLE;
static uint32_t chimePhaseStartMs = 0;
static uint32_t lastChimeCompleteMs = 0;

static uint8_t parseModeString(const char* modeStr) {
    if (modeStr == nullptr) {
        return MODE_SIGNAL_LOOSE;
    }
    if (strcmp(modeStr, "PROTECTED_REST") == 0) {
        return MODE_PROTECTED_REST;
    }
    if (strcmp(modeStr, "AWAKE") == 0) {
        return MODE_AWAKE;
    }
    if (strcmp(modeStr, "CALL_ASSIST") == 0) {
        return MODE_CALL_ASSIST;
    }
    if (strcmp(modeStr, "SIGNAL_LOOSE") == 0) {
        return MODE_SIGNAL_LOOSE;
    }
    if (strcmp(modeStr, "CALIBRATING") == 0) {
        return MODE_CALIBRATING;
    }
    return MODE_SIGNAL_LOOSE;
}

static void stopChime() {
    if (chimePhase != CHIME_IDLE) {
        noTone(PIEZO_PIN);
        chimePhase = CHIME_IDLE;
    }
}

static void startChime(uint32_t nowMs) {
    tone(PIEZO_PIN, CHIME_FREQ_LOW_HZ);
    chimePhase = CHIME_TONE1;
    chimePhaseStartMs = nowMs;
}

static void updatePiezoChime(uint32_t nowMs) {
    if (activeMode != MODE_CALL_ASSIST) {
        stopChime();
        return;
    }

    uint32_t elapsed = nowMs - chimePhaseStartMs;
    if (chimePhase == CHIME_IDLE) {
        if (nowMs - lastChimeCompleteMs >= CALL_REMINDER_INTERVAL_MS) {
            startChime(nowMs);
        }
    } else if (chimePhase == CHIME_TONE1 && elapsed >= CHIME_TONE1_MS) {
        noTone(PIEZO_PIN);
        chimePhase = CHIME_GAP;
        chimePhaseStartMs = nowMs;
    } else if (chimePhase == CHIME_GAP && elapsed >= CHIME_GAP_MS) {
        tone(PIEZO_PIN, CHIME_FREQ_HIGH_HZ);
        chimePhase = CHIME_TONE2;
        chimePhaseStartMs = nowMs;
    } else if (chimePhase == CHIME_TONE2 && elapsed >= CHIME_TONE2_MS) {
        noTone(PIEZO_PIN);
        chimePhase = CHIME_IDLE;
        lastChimeCompleteMs = nowMs;
    }
}

static bool maintainWiFi(uint32_t nowMs) {
    if (WiFi.status() == WL_CONNECTED) {
        if (!udpStarted) {
            udp.begin(UDP_BEACON_PORT);
            udpStarted = true;
            oledDirty = true;
        }
        return true;
    }
    if (udpStarted) {
        udpStarted = false;
        oledDirty = true;
    }
    if (nowMs - lastWifiAttemptMs >= WIFI_RECONNECT_MS) {
        lastWifiAttemptMs = nowMs;
        WiFi.disconnect(false);
        WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    }
    return false;
}

static void pollUdpCommands(uint32_t nowMs) {
    if (!udpStarted) {
        return;
    }
    char rxBuffer[UDP_RX_BUFFER_SIZE];
    int packetSize = udp.parsePacket();
    while (packetSize > 0) {
        if (packetSize >= static_cast<int>(UDP_RX_BUFFER_SIZE)) {
            udp.flush();
            packetSize = udp.parsePacket();
            continue;
        }
        int len = udp.read(rxBuffer, UDP_RX_BUFFER_SIZE - 1);
        if (len > 0) {
            rxBuffer[len] = '\0';
            JsonDocument doc;
            if (!deserializeJson(doc, rxBuffer)) {
                const char* modeStr = doc["mode"] | "";
                if (modeStr[0] != '\0') {
                    uint8_t nextMode = parseModeString(modeStr);
                    stateConfidence = doc["confidence"] | 0.0f;
                    statePAsleep = doc["p_asleep"] | 0.0f;
                    statePCall = doc["p_call"] | 0.0f;
                    stateSeq = doc["seq"] | 0UL;

                    const char* ch0 = doc["montage"][0] | "Fp1";
                    const char* ch1 = doc["montage"][1] | "Fp2";
                    snprintf(stateMontage, sizeof(stateMontage), "%.6s/%.6s", ch0, ch1);

                    if (nextMode == MODE_CALL_ASSIST && activeMode != MODE_CALL_ASSIST) {
                        startChime(nowMs);
                    } else if (nextMode != MODE_CALL_ASSIST) {
                        stopChime();
                    }

                    activeMode = nextMode;
                    hasPacket = true;
                    lastPacketMs = nowMs;
                    oledDirty = true;
                }
            }
        } else {
            udp.flush();
        }
        packetSize = udp.parsePacket();
    }
}

static void checkStaleLink(uint32_t nowMs) {
    if (activeMode != MODE_STALE && (nowMs - lastPacketMs > STALE_TIMEOUT_MS)) {
        activeMode = MODE_STALE;
        stopChime();
        oledDirty = true;
    }
}

static void fillRing(uint8_t r, uint8_t g, uint8_t b) {
    uint32_t color = strip.Color(r, g, b);
    for (uint16_t i = 0; i < NEOPIXEL_COUNT; i++) {
        strip.setPixelColor(i, color);
    }
}

static void updateNeoPixels(uint32_t nowMs) {
    if (nowMs - lastLedFrameMs < LED_FRAME_MS) {
        return;
    }
    lastLedFrameMs = nowMs;

    if (activeMode == MODE_PROTECTED_REST) {
        float phase = 2.0f * static_cast<float>(M_PI) * static_cast<float>(nowMs % 3600UL) / 3600.0f;
        float level = 0.20f + 0.80f * 0.5f * (1.0f - cosf(phase));
        uint32_t amber = strip.Color(
            static_cast<uint8_t>(255.0f * level),
            static_cast<uint8_t>(130.0f * level),
            static_cast<uint8_t>(15.0f * level)
        );
        uint32_t blue = strip.Color(
            static_cast<uint8_t>(30.0f * level),
            static_cast<uint8_t>(100.0f * level),
            static_cast<uint8_t>(255.0f * level)
        );
        for (uint16_t i = 0; i < NEOPIXEL_COUNT; i++) {
            strip.setPixelColor(i, (i % 2 == 0) ? amber : blue);
        }
    } else if (activeMode == MODE_AWAKE) {
        fillRing(24, 165, 65);
    } else if (activeMode == MODE_CALL_ASSIST) {
        float phase = 2.0f * static_cast<float>(M_PI) * static_cast<float>(nowMs % 900UL) / 900.0f;
        float level = 0.15f + 0.85f * 0.5f * (1.0f - cosf(phase));
        fillRing(0, static_cast<uint8_t>(220.0f * level), static_cast<uint8_t>(255.0f * level));
    } else if (activeMode == MODE_SIGNAL_LOOSE) {
        bool on = ((nowMs / 250UL) % 2UL) == 0UL;
        fillRing(on ? 220 : 0, on ? 15 : 0, on ? 30 : 0);
    } else if (activeMode == MODE_CALIBRATING) {
        uint16_t head = static_cast<uint16_t>((nowMs / 90UL) % NEOPIXEL_COUNT);
        uint16_t tail1 = (head + NEOPIXEL_COUNT - 1) % NEOPIXEL_COUNT;
        uint16_t tail2 = (head + NEOPIXEL_COUNT - 2) % NEOPIXEL_COUNT;
        strip.clear();
        strip.setPixelColor(head, strip.Color(170, 50, 255));
        strip.setPixelColor(tail1, strip.Color(75, 20, 130));
        strip.setPixelColor(tail2, strip.Color(25, 6, 45));
    } else {
        bool on = ((nowMs / 500UL) % 2UL) == 0UL;
        fillRing(on ? 120 : 0, on ? 95 : 0, 0);
    }

    strip.show();
}

static const char* bannerForMode() {
    switch (activeMode) {
        case MODE_PROTECTED_REST: return "PROT REST";
        case MODE_AWAKE:          return "AWAKE";
        case MODE_CALL_ASSIST:    return "CALL NURSE";
        case MODE_SIGNAL_LOOSE:   return "SIG LOOSE";
        case MODE_CALIBRATING:    return "CALIBRATE";
        default:                  return "LINK LOST";
    }
}

static void nursePromptsForMode(const char*& line1, const char*& line2) {
    switch (activeMode) {
        case MODE_PROTECTED_REST:
            line1 = "Patient sleeping.";
            line2 = "Batch routine checks.";
            break;
        case MODE_AWAKE:
            line1 = "Patient awake.";
            line2 = "Safe for room entry.";
            break;
        case MODE_CALL_ASSIST:
            line1 = "SILENT CALL ACTIVE";
            line2 = "Attend bedside now!";
            break;
        case MODE_SIGNAL_LOOSE:
            line1 = "Check forehead leads";
            line2 = "and gel contact.";
            break;
        case MODE_CALIBRATING:
            line1 = "Hold calm/effort...";
            line2 = "Calibrating call.";
            break;
        default:
            line1 = hasPacket ? "Edge stream offline." : "Start edge server";
            line2 = hasPacket ? "Check Wi-Fi / PC." : "or replay source.";
            break;
    }
}

static int clampPercent(float val) {
    int pct = static_cast<int>(lroundf(val * 100.0f));
    if (pct < 0) {
        return 0;
    }
    if (pct > 100) {
        return 100;
    }
    return pct;
}

static void renderOled(uint32_t nowMs) {
    if (!oledReady) {
        return;
    }
    if (!oledDirty && (nowMs - lastOledMs < OLED_REFRESH_MS)) {
        return;
    }
    oledDirty = false;
    lastOledMs = nowMs;

    display.clearDisplay();

    // All banner labels are <= 10 chars so setTextSize(2) (12 px/char) fits inside 128 px.
    const char* banner = bannerForMode();
    int16_t bannerWidth = static_cast<int16_t>(strlen(banner)) * 12;
    int16_t bannerX = (OLED_WIDTH - bannerWidth) / 2;
    if (bannerX < 0) {
        bannerX = 0;
    }
    display.fillRect(0, 0, OLED_WIDTH, 20, SSD1306_WHITE);
    display.setTextColor(SSD1306_BLACK);
    display.setTextSize(2);
    display.setCursor(bannerX, 2);
    display.print(banner);

    display.setTextColor(SSD1306_WHITE);
    display.setTextSize(1);

    char row1[24];
    char row2[24];
    if (activeMode == MODE_STALE) {
        snprintf(
            row1,
            sizeof(row1),
            "WIFI: %s",
            (WiFi.status() == WL_CONNECTED) ? "CONNECTED" : "RECONNECTING"
        );
        if (hasPacket) {
            snprintf(row2, sizeof(row2), "NO UDP >10s  #%lu", static_cast<unsigned long>(stateSeq));
        } else {
            snprintf(row2, sizeof(row2), "UDP PORT %d WAIT", UDP_BEACON_PORT);
        }
    } else {
        snprintf(row1, sizeof(row1), "CONF:%3d%%  %s", clampPercent(stateConfidence), stateMontage);
        snprintf(
            row2,
            sizeof(row2),
            "S:%3d%% C:%3d%% #%lu",
            clampPercent(statePAsleep),
            clampPercent(statePCall),
            static_cast<unsigned long>(stateSeq)
        );
    }

    display.setCursor(0, 23);
    display.print(row1);
    display.setCursor(0, 33);
    display.print(row2);

    display.drawFastHLine(0, 43, OLED_WIDTH, SSD1306_WHITE);

    const char* prompt1 = "";
    const char* prompt2 = "";
    nursePromptsForMode(prompt1, prompt2);
    display.setCursor(0, 46);
    display.print(prompt1);
    display.setCursor(0, 56);
    display.print(prompt2);

    display.display();
}

void setup() {
    Serial.begin(115200);
    pinMode(PIEZO_PIN, OUTPUT);
    noTone(PIEZO_PIN);

    strip.begin();
    strip.setBrightness(NEOPIXEL_BRIGHTNESS);
    strip.clear();
    strip.show();

    Wire.begin(OLED_SDA, OLED_SCL);
    oledReady = display.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR);
    if (!oledReady) {
        Serial.println("WARN: SSD1306 OLED init failed; continuing with NeoPixel + Piezo.");
    }

    WiFi.mode(WIFI_STA);
    WiFi.setSleep(false);
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    lastWifiAttemptMs = millis();
    lastPacketMs = millis();
    lastChimeCompleteMs = millis();
}

void loop() {
    uint32_t nowMs = millis();
    maintainWiFi(nowMs);
    pollUdpCommands(nowMs);
    checkStaleLink(nowMs);
    updatePiezoChime(nowMs);
    updateNeoPixels(nowMs);
    renderOled(nowMs);
}
