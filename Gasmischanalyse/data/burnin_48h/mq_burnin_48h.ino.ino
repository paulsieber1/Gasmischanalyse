#include <Arduino.h>

// --- Pin-Belegung ---
const int PIN_VH    = 33;  // Heizspannung MQ-9 (hinter 10k/10k-Teiler)
const int PIN_MQ2   = 36;  // VP (K1)
const int PIN_MQ3   = 39;  // VN (K2)
const int PIN_MQ135 = 34;  // GPIO 34 (K3)
const int PIN_MQ138 = 35;  // GPIO 35 (K4)
const int PIN_MQ9   = 32;  // GPIO 32 (K5)
const int PIN_RELAY = 26;  // HL-51 Relais (Active-LOW)

// Relais-Pegel (Active-LOW: LOW = 5V auf NO, HIGH = 1.5V auf NC)
const int RELAY_5V  = LOW;
const int RELAY_1V5 = HIGH;

// MQ-9 Heizzyklus: 60 s @ 5V, 90 s @ 1.5V (Gesamtzyklus = 150 s)
const unsigned long PHASE_5V_SEC  = 60UL;
const unsigned long CYCLE_LEN_SEC = 150UL;

unsigned long lastTickMs = 0;
unsigned long sec = 0;
bool currentIs5V = true;

// 2x Dummy-Read zum Umladen des S&H-Kondensators + 8x Mittelwert
int readPinMv(int pin) {
  analogReadMilliVolts(pin);
  analogReadMilliVolts(pin);

  long sum = 0;
  const int samples = 8;
  for (int i = 0; i < samples; i++) {
    sum += analogReadMilliVolts(pin);
  }
  return (int)(sum / samples);
}

void setup() {
  Serial.begin(115200);

  // Relais direkt im 5V-Zustand starten
  digitalWrite(PIN_RELAY, RELAY_5V);
  pinMode(PIN_RELAY, OUTPUT);

  analogReadResolution(12);

  // 1) VH-Pin mit 11 dB in der Hardware initialisieren
  analogSetAttenuation(ADC_11db);
  analogReadMilliVolts(PIN_VH);
  analogSetPinAttenuation(PIN_VH, ADC_11db);

  // 2) Alle 5 Sensor-Pins mit 2.5 dB in der Hardware initialisieren
  analogSetAttenuation(ADC_2_5db);
  analogReadMilliVolts(PIN_MQ2);
  analogReadMilliVolts(PIN_MQ3);
  analogReadMilliVolts(PIN_MQ135);
  analogReadMilliVolts(PIN_MQ138);
  analogReadMilliVolts(PIN_MQ9);

  analogSetPinAttenuation(PIN_MQ2,   ADC_2_5db);
  analogSetPinAttenuation(PIN_MQ3,   ADC_2_5db);
  analogSetPinAttenuation(PIN_MQ135, ADC_2_5db);
  analogSetPinAttenuation(PIN_MQ138, ADC_2_5db);
  analogSetPinAttenuation(PIN_MQ9,   ADC_2_5db);

  delay(150);
  lastTickMs = millis();
}

void loop() {
  unsigned long now = millis();
  if (now - lastTickMs >= 1000UL) {
    lastTickMs += 1000UL;  // Driftfreier Sekundentakt ueber 48 h

    bool is5V = (sec % CYCLE_LEN_SEC) < PHASE_5V_SEC;

    if (is5V != currentIs5V) {
      digitalWrite(PIN_RELAY, is5V ? RELAY_5V : RELAY_1V5);
      currentIs5V = is5V;
      delay(30);  // Relais-Prellen und Einschwingen der Heizspannung abwarten
    }

    // 1) Globale mV-Kalibrierkurve auf 11 dB -> vh messen
    analogSetAttenuation(ADC_11db);
    int vh = readPinMv(PIN_VH);

    // 2) Globale mV-Kalibrierkurve auf 2.5 dB -> alle 5 Sensoren messen
    analogSetAttenuation(ADC_2_5db);
    int mq2   = readPinMv(PIN_MQ2);
    int mq3   = readPinMv(PIN_MQ3);
    int mq135 = readPinMv(PIN_MQ135);
    int mq138 = readPinMv(PIN_MQ138);
    int mq9   = readPinMv(PIN_MQ9);

    // CSV-Ausgabe passend zum Python-Logger: sec,phase,vh,mq2,mq3,mq135,mq138,mq9
    Serial.printf("%lu,%s,%d,%d,%d,%d,%d,%d\n",
                  sec,
                  is5V ? "5V" : "1.5V",
                  vh, mq2, mq3, mq135, mq138, mq9);

    sec++;
  }
}
