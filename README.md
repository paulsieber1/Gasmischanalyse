# KI-gestützte elektronische Nase (e-Nose) zur Gasmischanalyse

Begleitendes Daten-, Code- und Dokumentations-Repository zur Bachelorarbeit im Studiengang Elektrotechnik an der IU Internationale Hochschule:

> **Technische Konzeption und Systemarchitektur einer KI-gestützten elektronischen Nase (e-Nose) zur Gasmischanalyse**  
> Paul Sieber · IU Internationale Hochschule · 2026

## Überblick

Das Projekt realisiert ein kostengünstiges 5-Kanal-MOX-Gassensorarray (< 70 € reine Elektronik-Materialkosten) zur qualitativen Klassifikation und quantitativen Konzentrationsbestimmung binärer VOC-Gasgemische (**Ethanol** und **Aceton**, 100–600 ppm) im Hinblick auf die Arbeitsplatzgrenzwerte der **TRGS 900** (Ethanol: 200 ppm, Aceton: 500 ppm).

### Hardware-Architektur
* **Steuerung:** ESP32-WROOM-32D (1-Hz-Zustandsautomat, USB-UART 115.200 Baud)
* **Sensorarray:** 5× MOX-Sensoren (MQ-2, MQ-3, MQ-9, MQ-135, MQ-138) + DHT22 (Temperatur & rel. Luftfeuchte)
* **Signalwandlung:** 2× externer 16-Bit-ΔΣ-ADC (ADS1115 über I²C, 1:1-Spannungsteiler, zeitsynchrones $V_C$-Monitoring)
* **Temperaturmodulation:** EMV-freie, gestufte DC-Umschaltung am MQ-9 per 3,3-V-SPDT-Relais und LM2596 (60 s @ 5,0 V / 90 s @ 1,50 V)
* **Prüfstand:** Gasdichte 3,0-L-Borosilikatglaskammer (Nettovolumen 2,85 L) mit 5-V-Axiallüfter und Butylkautschuk-Septum
* **Materialkosten:** 68,90 € (Messelektronik) / 90,70 € (gesamter Prüfstand)

## Repository-Struktur

```text
Gasmischanalyse/
├── README.md
└── Gasmischanalyse/
    ├── firmware/          # ESP32-Firmware (BURN_IN / MEASURE, ADS1115, DHT22, Relais)
    ├── python/            # Serieller CSV-Datenlogger, evaluate_pipeline.py, requirements.txt
    ├── data/
    │   ├── messdaten/     # 40 randomisierte Kammermessläufe (16.839 Zeilen, 0 NaN, 80 Zyklen)
    │   └── burnin_48h/    # 48,19-h-Einbrennprotokolle (168.790 Sekundensätze, CSV & Log)
    └── docs/
        ├── schaltplan/        # Vollständiger Schaltplan (Abb. 3.2) in hoher Auflösung
        ├── realaufbau/        # Fotos von Messkammer, Deckel, Sternverteilung & Elektronik
        └── abbildungen/  # Auswertegrafiken aus Kapitel 1 bis 5 (Abb. 1.1–5.6, 300 dpi)
```

## Zentrale Ergebnisse (5-fache `StratifiedGroupKFold` nach `run_id`, Set C, $n = 70$ Zyklen)

| Auswertestufe / Prüfung | Modell / Zielgröße | Ergebnis |
| :--- | :--- | :--- |
| **Stufe 1: Klassifikation (4 Klassen)** | RBF-SVM ($C=100$, $\gamma=0{,}03$) | **82,9 %** Accuracy · **0,838** Macro-F1 · **100,0 %** Frischluft-/H₂O-Blank-Trennung |
| **Stufe 2: Regression Ethanol** | 2-Stufen-MLP (32 × 16 ReLU) | MAE **41,2 ppm** · RMSE **61,9 ppm** · $R^2 =$ **0,883** |
| **Stufe 2: Regression Aceton** | 2-Stufen-MLP (32 × 16 ReLU) | MAE **34,9 ppm** · RMSE **56,6 ppm** · $R^2 =$ **0,918** |
| **TRGS-900-AGW Ethanol ($\ge 200$ ppm)** | 2-Stufen-MLP (Set C) | **100,0 %** Recall (24/24) · **97,1 %** Gesamtgenauigkeit |
| **TRGS-900-AGW Aceton ($\ge 500$ ppm)** | 2-Stufen-MLP (Set C) | **0** Fehlalarme (100,0 % Spezifität) · **88,6 %** Gesamtgenauigkeit |
| **Nullpunkt-Fehlalarme (Blanks)** | 1-Stufen-MLP vs. 2-Stufen-MLP | Reduktion von max. 45,9 ppm auf **0,0 ppm** |
| **Störgasprüfung (ungesehenes IPA)** | 100–600 ppm ($n = 10$ Zyklen) | Ab 300 ppm als *Gemisch* eingestuft; ab 500 ppm Ethanol-AGW-Fehlalarme (Closed-Set-Grenze) |

## Reproduktion der Auswertung (Kapitel 5)

Voraussetzung: Python $\ge$ 3.10. Alle Tabellenkennzahlen (Tab. 5.1–5.3), der Isopropanol-Störgastest sowie alle sechs Abbildungen (Abb. 5.1–5.6) lassen sich vollständig aus den Rohdaten reproduzieren:

```bash
git clone [https://github.com/paulsieber1/Gasmischanalyse.git](https://github.com/paulsieber1/Gasmischanalyse.git)
cd Gasmischanalyse

pip install -r Gasmischanalyse/python/requirements.txt

python Gasmischanalyse/python/evaluate_pipeline.py \
  --data-dir Gasmischanalyse/data/messdaten \
  --burnin-dir Gasmischanalyse/data/burnin_48h \
  --out-dir Gasmischanalyse/docs/abbildungen_kap5
```

Für eine reine Konsolenausgabe aller Metriken ohne Überschreiben der Grafiken kann das Flag `--no-plots` ergänzt werden.
