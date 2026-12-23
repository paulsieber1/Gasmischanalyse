#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_ADS1X15.h>
#include <DHT.h>

// ===================== PIN-KONFIGURATION =====================
constexpr int I2C_SDA   = 32;
constexpr int I2C_SCL   = 33;
constexpr int DHT_PIN   = 27;
constexpr int RELAY_PIN = 26;

// Relais-Polarität (aktueller Aufbau: NO = 5,0 V, NC = 1,5 V, Low-Level-Trigger)
// Falls Vc_mq9 bei 5 V falsch herum liegt, einfach LOW und HIGH tauschen:
constexpr uint8_t RELAY_5V  = LOW;   // Relais angezogen -> NO (5,0 V)
constexpr uint8_t RELAY_1V5 = HIGH;  // Relais abgefallen -> NC (1,5 V)

// ===================== KALIBRIERUNG (1:1-TEILER) =====================
// Reihenfolge: MQ2, MQ3, MQ9, MQ135, MQ138, Vc_5v, Vc_mq9
// Falls du deine Widerstände per Multimeter ausgemessen hast, hier k1..k7 eintragen:
constexpr float K_DIV[7] = {2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f};

// ===================== TIMING =====================
constexpr unsigned long SAMPLE_INTERVAL_MS = 1000UL;   // 1 Hz
constexpr unsigned long DHT_INTERVAL_MS    = 2500UL;   // >= 2 s für DHT22
constexpr unsigned long HIGH_PHASE_MS      = 60000UL;  // 60 s @ 5,0 V
constexpr unsigned long LOW_PHASE_MS       = 90000UL;  // 90 s @ 1,5 V
constexpr unsigned long SETTLING_MS        = 2000UL;   // 2,0 s Prellschutz
constexpr int OVERSAMPLING_N               = 4;        // 4x Mittelung pro Kanal

// ===================== OBJEKTE =====================
Adafruit_ADS1115 ads1; // 0x48: A0=MQ2, A1=MQ3, A2=MQ9, A3=MQ135
Adafruit_ADS1115 ads2; // 0x49: A0=MQ138, A1=Vc_5v, A2=Vc_mq9, A3=GND
DHT dht(DHT_PIN, DHT22);

bool ads1Ok = false;
bool ads2Ok = false;

// ===================== ZUSTANDSAUTOMAT =====================
enum OperatingMode { MODE_BURN_IN, MODE_MEASURE };
enum MeasurePhase  { PHASE_BURN_IN, PHASE_HIGH_5V, PHASE_LOW_1V5 };

OperatingMode currentMode = MODE_BURN_IN;
MeasurePhase  currentPhase = PHASE_BURN_IN;

uint32_t cycleId = 0;
bool relayIs5V = true;

unsigned long phaseStartMs      = 0;
unsigned long lastRelaySwitchMs = 0;
unsigned long lastSampleMs      = 0;
unsigned long lastDhtMs         = 0;

float lastTempC = NAN;
float lastRhPct = NAN;
int dhtFailCount = 0;

String cmdBuffer = "";

// ===================== HILFSFUNKTIONEN =====================
void setRelay5V(bool enable5V) {
  if (relayIs5V != enable5V) {
    relayIs5V = enable5V;
    digitalWrite(RELAY_PIN, enable5V ? RELAY_5V : RELAY_1V5);
    lastRelaySwitchMs = millis();
  }
}

void enterBurnIn() {
  currentMode = MODE_BURN_IN;
  currentPhase = PHASE_BURN_IN;
  cycleId = 0;
  phaseStartMs = millis();
  setRelay5V(true);
  Serial.println("# MODE=BURN_IN (alle 5 Sensoren fest an 5,0 V)");
}

void enterMeasure() {
  currentMode = MODE_MEASURE;
  currentPhase = PHASE_HIGH_5V;
  cycleId = 1;
  phaseStartMs = millis();
  setRelay5V(true);
  Serial.println("# MODE=MEASURE (150-s-Zyklus gestartet: 60 s 5,0 V / 90 s 1,5 V)");
}

float readChannelVolts(Adafruit_ADS1115 &ads, bool ok, uint8_t ch, float kDiv) {
  if (!ok) return NAN;
  int32_t sum = 0;
  for (int i = 0; i < OVERSAMPLING_N; i++) {
    sum += ads.readADC_SingleEnded(ch);
  }
  float avgRaw = static_cast<float>(sum) / OVERSAMPLING_N;
  float vAdc = ads.computeVolts(static_cast<int16_t>(roundf(avgRaw)));
  if (vAdc < 0.0f) vAdc = 0.0f;
  return vAdc * kDiv;
}

void handleSerialCommands() {
  while (Serial.available() > 0) {
    char c = static_cast<char>(Serial.read());
    if (c == '\n' || c == '\r') {
      cmdBuffer.trim();
      cmdBuffer.toUpperCase();
      if (cmdBuffer == "BURN_IN") {
        enterBurnIn();
      } else if (cmdBuffer == "MEASURE") {
        enterMeasure();
      } else if (cmdBuffer == "HEADER") {
        Serial.println("timestamp_ms,cycle_id,phase,settling,V_mq2,V_mq3,V_mq9,V_mq135,V_mq138,Vc_5v,Vc_mq9,temp_C,rh_pct");
      }
      cmdBuffer = "";
    } else if (cmdBuffer.length() < 32) {
      cmdBuffer += c;
    }
  }
}

void updateStateMachine(unsigned long now) {
  if (currentMode != MODE_MEASURE) return;

  if (currentPhase == PHASE_HIGH_5V && (now - phaseStartMs >= HIGH_PHASE_MS)) {
    currentPhase = PHASE_LOW_1V5;
    phaseStartMs = now;
    setRelay5V(false);
  } else if (currentPhase == PHASE_LOW_1V5 && (now - phaseStartMs >= LOW_PHASE_MS)) {
    cycleId++;
    currentPhase = PHASE_HIGH_5V;
    phaseStartMs = now;
    setRelay5V(true);
  }
}

void updateDht(unsigned long now) {
  if (now - lastDhtMs < DHT_INTERVAL_MS) return;
  lastDhtMs = now;

  float t = dht.readTemperature();
  float h = dht.readHumidity();

  if (!isnan(t) && !isnan(h)) {
    lastTempC = t;
    lastRhPct = h;
    dhtFailCount = 0;
  } else {
    dhtFailCount++;
    if (dhtFailCount >= 3) {
      lastTempC = NAN;
      lastRhPct = NAN;
    }
  }
}

const char* phaseToStr(MeasurePhase p) {
  switch (p) {
    case PHASE_HIGH_5V: return "HIGH_5V";
    case PHASE_LOW_1V5: return "LOW_1V5";
    default:            return "BURN_IN";
  }
}

// ===================== SETUP & LOOP =====================
void setup() {
  Serial.begin(115200);
  delay(500);

  pinMode(RELAY_PIN, OUTPUT);
  relayIs5V = true;
  digitalWrite(RELAY_PIN, RELAY_5V);
  lastRelaySwitchMs = millis();

  Wire.begin(I2C_SDA, I2C_SCL);
  Wire.setClock(100000); // 100 kHz Standard-Mode

  ads1Ok = ads1.begin(0x48, &Wire);
  if (ads1Ok) {
    ads1.setGain(GAIN_ONE); // +/- 4.096 V (125 uV/LSB)
    ads1.setDataRate(RATE_ADS1115_128SPS);
  } else {
    Serial.println("# WARNUNG: ADS1115 #1 (0x48) nicht gefunden!");
  }

  ads2Ok = ads2.begin(0x49, &Wire);
  if (ads2Ok) {
    ads2.setGain(GAIN_ONE);
    ads2.setDataRate(RATE_ADS1115_128SPS);
  } else {
    Serial.println("# WARNUNG: ADS1115 #2 (0x49) nicht gefunden!");
  }

  dht.begin();
  delay(2000); // DHT22 Startzeit
  lastDhtMs = millis() - DHT_INTERVAL_MS;
  updateDht(millis());

  Serial.println("# e-Nose Firmware bereit (Befehle: BURN_IN | MEASURE | HEADER)");
  Serial.println("timestamp_ms,cycle_id,phase,settling,V_mq2,V_mq3,V_mq9,V_mq135,V_mq138,Vc_5v,Vc_mq9,temp_C,rh_pct");

  lastSampleMs = millis();
}

void loop() {
  unsigned long now = millis();

  handleSerialCommands();
  updateStateMachine(now);
  updateDht(now);

  if (now - lastSampleMs >= SAMPLE_INTERVAL_MS) {
    lastSampleMs += SAMPLE_INTERVAL_MS;
    // Schutz gegen Drift nach langen Pausen
    if (now - lastSampleMs > SAMPLE_INTERVAL_MS) {
      lastSampleMs = now;
    }

    int settling = (now - lastRelaySwitchMs < SETTLING_MS) ? 1 : 0;

    float v_mq2   = readChannelVolts(ads1, ads1Ok, 0, K_DIV[0]);
    float v_mq3   = readChannelVolts(ads1, ads1Ok, 1, K_DIV[1]);
    float v_mq9   = readChannelVolts(ads1, ads1Ok, 2, K_DIV[2]);
    float v_mq135 = readChannelVolts(ads1, ads1Ok, 3, K_DIV[3]);

    float v_mq138 = readChannelVolts(ads2, ads2Ok, 0, K_DIV[4]);
    float vc_5v   = readChannelVolts(ads2, ads2Ok, 1, K_DIV[5]);
    float vc_mq9  = readChannelVolts(ads2, ads2Ok, 2, K_DIV[6]);

    Serial.printf(
      "%lu,%lu,%s,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.2f,%.2f\n",
      now,
      static_cast<unsigned long>(cycleId),
      phaseToStr(currentPhase),
      settling,
      v_mq2, v_mq3, v_mq9, v_mq135, v_mq138,
      vc_5v, vc_mq9,
      lastTempC, lastRhPct
    );
  }
}
