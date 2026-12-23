"""
Geführter Messdaten-Logger für die 5-Sensor-e-Nose (40er-Versuchsreihe)
Kompatibel mit ESP32-Firmware (115200 Baud, Befehle: BURN_IN, MEASURE, HEADER)

Voraussetzung:
    pip install pyserial

WICHTIG vor dem Start:
    Arduino IDE Serial Monitor schließen, sonst ist COM3 blockiert!

Aufrufbeispiele:
    python logger.py                   # Startet automatisch den nächsten offenen Lauf (COM3)
    python logger.py --port COM4       # Anderen COM-Port nutzen
    python logger.py --list            # Zeigt alle 40 Läufe inkl. Status und Dosierung (uL / IE)
    python logger.py --run 0           # Separater Vortest (300 ppm Ethanol, zählt nicht zu 1..40)
    python logger.py --run 7           # Gezielt Lauf 7 starten (z. B. zur Wiederholung)
"""

import argparse
import csv
import random
import sys
import time
from datetime import datetime
from pathlib import Path

try:
    import winsound
    HAS_WINSOUND = True
except ImportError:
    HAS_WINSOUND = False

# =============================================================================
# KONFIGURATION
# =============================================================================
DEFAULT_PORT = "COM3"
BAUDRATE = 115200
OUTPUT_DIR = Path("messdaten")
RANDOM_SEED = 42

# Messablauf pro Lauf (Sekunden)
DUR_BASELINE_S = 60     # Phase 1: Baseline in BURN_IN (Kammer geschlossen, sauber)
DUR_INJECT_S   = 60     # Phase 2: Injektion + Mischen in BURN_IN
DUR_MEASURE_S  = 300    # Phase 3: Messung in MEASURE (2 x 150 s MQ-9-Zyklus)
TOTAL_DUR_S    = DUR_BASELINE_S + DUR_INJECT_S + DUR_MEASURE_S  # 420 s

# Kammer- & Stoffdaten (Netto-Kammervolumen V_net = 2,85 L, T_ref = 30 °C)
R_GAS = 8.3144626
P_ATM = 101325.0
V_NET_M3 = 2.85e-3
T_REF_K = 303.15
N_AIR_MOL = P_ATM * V_NET_M3 / (R_GAS * T_REF_K)

# Reinheiten der verwendeten Flaschen (Volumenanteil) bei 1:10-Stammlösung
SUBSTANCES = {
    "ethanol":     {"M": 46.07, "rho": 0.789, "purity": 0.965, "stock_factor": 10.0},
    "aceton":      {"M": 58.08, "rho": 0.784, "purity": 0.995, "stock_factor": 10.0},
    "isopropanol": {"M": 60.10, "rho": 0.786, "purity": 0.999, "stock_factor": 10.0},
}

ESP_COLS = [
    "timestamp_ms", "cycle_id", "phase", "settling",
    "V_mq2", "V_mq3", "V_mq9", "V_mq135", "V_mq138",
    "Vc_5v", "Vc_mq9", "temp_C", "rh_pct",
]
CSV_HEADER = ["pc_time", "elapsed_s", "stage"] + ESP_COLS


# =============================================================================
# DOSIERBERECHNUNG & 40ER-MESSPLAN
# =============================================================================
def calc_stock_uL(substance: str, ppm: int) -> float:
    """Berechnet das benötigte Volumen [uL] der 1:10-Stammlösung inkl. Reinheitskorrektur."""
    if ppm <= 0:
        return 0.0
    p = SUBSTANCES[substance]
    n_gas = N_AIR_MOL * ppm * 1e-6
    m_pure_g = n_gas * p["M"]
    v_pure_uL = (m_pure_g / p["rho"]) * 1000.0
    v_bottle_uL = v_pure_uL / p["purity"]
    return v_bottle_uL * p["stock_factor"]


def _make_run_dict(run_id, block, label, e_ppm, a_ppm, i_ppm, h2o_uL):
    e_uL = round(calc_stock_uL("ethanol", e_ppm), 3)
    a_uL = round(calc_stock_uL("aceton", a_ppm), 3)
    i_uL = round(calc_stock_uL("isopropanol", i_ppm), 3)
    return {
        "run_id": run_id,
        "block": block,
        "label": label,
        "etoh_ppm": e_ppm,
        "ace_ppm": a_ppm,
        "ipa_ppm": i_ppm,
        "etoh_uL": e_uL,
        "ace_uL": a_uL,
        "ipa_uL": i_uL,
        "h2o_uL": round(h2o_uL, 3),
        "filename": f"run_{run_id:02d}_{label}.csv",
    }


def build_plan():
    """Erstellt die reproduzierbar randomisierte 40er-Versuchsmatrix (Seed 42)."""
    raw = []
    # Block 1: Nullgas & Wasser-Blindproben (5 Läufe)
    raw.append(("Blank", "nullgas_0uL_r1", 0, 0, 0, 0.0))
    raw.append(("Blank", "nullgas_0uL_r2", 0, 0, 0, 0.0))
    raw.append(("Blank", "wasser_15uL",    0, 0, 0, 15.0))
    raw.append(("Blank", "wasser_30uL",    0, 0, 0, 30.0))
    raw.append(("Blank", "wasser_45uL",    0, 0, 0, 45.0))

    # Block 2: Ethanol (5 Stufen x 2 = 10 Läufe)
    for ppm in (100, 200, 300, 500, 600):
        for rep in (1, 2):
            raw.append(("Ethanol", f"etoh_{ppm}ppm_r{rep}", ppm, 0, 0, 0.0))

    # Block 3: Aceton (5 Stufen x 2 = 10 Läufe)
    for ppm in (100, 200, 300, 500, 600):
        for rep in (1, 2):
            raw.append(("Aceton", f"aceton_{ppm}ppm_r{rep}", 0, ppm, 0, 0.0))

    # Block 4: Zweistoffgemische Ethanol + Aceton (5 Kombis x 2 = 10 Läufe)
    for e_ppm, a_ppm in ((100, 100), (100, 300), (100, 500), (300, 100), (300, 300)):
        for rep in (1, 2):
            raw.append(("Gemisch", f"mix_etoh{e_ppm}_ace{a_ppm}_r{rep}", e_ppm, a_ppm, 0, 0.0))

    # Block 5: Isopropanol ungesehenes Störgas (5 Stufen x 1 = 5 Läufe)
    for ppm in (100, 200, 300, 500, 600):
        raw.append(("Isopropanol", f"ipa_{ppm}ppm_r1", 0, 0, ppm, 0.0))

    rng = random.Random(RANDOM_SEED)
    rng.shuffle(raw)

    return [
        _make_run_dict(run_id, block, label, e_ppm, a_ppm, i_ppm, h2o_uL)
        for run_id, (block, label, e_ppm, a_ppm, i_ppm, h2o_uL) in enumerate(raw, start=1)
    ]


def get_pretest_run():
    return _make_run_dict(0, "Vortest", "test_etoh_300ppm", 300, 0, 0, 0.0)


def format_dosing_instructions(run: dict) -> str:
    parts = []
    if run["etoh_uL"] > 0:
        parts.append(f"EtOH-Spritze: {run['etoh_uL']:.1f} uL ({run['etoh_uL']/10:.2f} IE)")
    if run["ace_uL"] > 0:
        parts.append(f"Aceton-Spritze: {run['ace_uL']:.1f} uL ({run['ace_uL']/10:.2f} IE)")
    if run["ipa_uL"] > 0:
        parts.append(f"IPA-Spritze: {run['ipa_uL']:.1f} uL ({run['ipa_uL']/10:.2f} IE)")
    if run["h2o_uL"] > 0:
        parts.append(f"H2O-Spritze: {run['h2o_uL']:.1f} uL ({run['h2o_uL']/10:.2f} IE)")
    if not parts:
        return "NICHTS injizieren (Nullgas / trockene Frischluft, Kammer geschlossen lassen)"
    return "  +  ".join(parts)


def beep(freq=1000, duration_ms=300, count=1):
    for _ in range(count):
        if HAS_WINSOUND:
            winsound.Beep(freq, duration_ms)
        else:
            print("\a", end="", flush=True)
        if count > 1:
            time.sleep(0.12)


def is_run_done(run: dict) -> bool:
    p = OUTPUT_DIR / run["filename"]
    return p.exists() and p.stat().st_size > 2000


def print_plan(plan):
    done_cnt = sum(1 for r in plan if is_run_done(r))
    print(f"\n40er-Versuchsplan (Seed {RANDOM_SEED}) — erledigt: {done_cnt}/40")
    print("=" * 105)
    print(f"{'Nr':>3} | {'St':2} | {'Block':11} | {'Label':24} | {'Dosierung (1:10 Stammlösung, U-100 IE)'}")
    print("-" * 105)
    for r in plan:
        st = "OK" if is_run_done(r) else "  "
        print(f"{r['run_id']:3d} | {st} | {r['block']:11} | {r['label']:24} | {format_dosing_instructions(r)}")
    print("=" * 105)


# =============================================================================
# SERIELLE KOMMUNIKATION & MESSABLAUF
# =============================================================================
def parse_esp_line(raw_line: str):
    line = raw_line.strip()
    if not line or line.startswith("#") or line.startswith("timestamp_ms"):
        return None
    parts = line.split(",")
    if len(parts) != len(ESP_COLS):
        return None
    try:
        int(parts[0])
        int(parts[1])
        float(parts[4])
        float(parts[12])
    except ValueError:
        return None
    return parts


def send_cmd(ser, cmd: str):
    ser.write((cmd.strip() + "\n").encode("ascii"))
    ser.flush()


def live_baseline_check(ser, run: dict) -> bool:
    """Zeigt Live-Werte der Kammer an, bis der Nutzer den Start mit ENTER bestätigt."""
    while True:
        print("\n" + "=" * 78)
        print(f"NÄCHSTER LAUF:  #{run['run_id']:02d}  |  Block: {run['block']}  |  {run['label']}")
        print(f"DOSIERUNG:      {format_dosing_instructions(run)}")
        print("=" * 78)
        print("Checkliste vor dem Start:")
        print("  1. Kammer nach dem Spülen wieder fest verclipst (keine Kabel in der Dichtung)")
        print("  2. Filterpapier unter dem Septum trocken/frisch")
        print("  3. Spritze(n) blasenfrei aufgezogen und griffbereit")
        print("\nLive-Ansicht (5 Sekunden Vorschau zur Baseline-Kontrolle):")

        send_cmd(ser, "BURN_IN")
        ser.reset_input_buffer()
        shown = 0
        t0 = time.time()
        while shown < 5 and (time.time() - t0) < 10.0:
            raw = ser.readline().decode("utf-8", errors="ignore")
            vals = parse_esp_line(raw)
            if vals:
                shown += 1
                print(
                    f"  MQ2={vals[4]}V  MQ3={vals[5]}V  MQ9={vals[6]}V  "
                    f"MQ135={vals[7]}V  MQ138={vals[8]}V  |  "
                    f"Vc5={vals[9]}V  T={vals[11]}°C  rH={vals[12]}%"
                )

        if shown == 0:
            print("WARNUNG: Keine gültigen Daten vom ESP32 empfangen! Port/Strom prüfen.")

        ans = input("\n[ENTER] = Lauf starten  |  [r] = nochmal 5s Live-Werte  |  [q] = Beenden: ").strip().lower()
        if ans == "r":
            continue
        if ans == "q":
            return False
        return True


def execute_run(ser, run: dict) -> bool:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    target_path = OUTPUT_DIR / run["filename"]

    if target_path.exists():
        ts_bak = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = OUTPUT_DIR / f"{target_path.stem}_ALT_{ts_bak}.csv"
        target_path.rename(backup)
        print(f"Hinweis: Vorhandene Datei gesichert als {backup.name}")

    temp_path = OUTPUT_DIR / f"{target_path.stem}_LAEUFT.csv"
    started_iso = datetime.now().isoformat(timespec="seconds")

    send_cmd(ser, "BURN_IN")
    time.sleep(0.2)
    ser.reset_input_buffer()

    t_start = time.monotonic()
    injected_prompted = False
    measure_sent = False
    rows_written = 0
    aborted = False

    print(f"\n>>> LAUF #{run['run_id']:02d} GESTARTET ({TOTAL_DUR_S} s = 7 min) <<<")
    print("Phase 1/3: BASELINE (60 s) — NICHT injizieren!")

    try:
        with temp_path.open("w", newline="", encoding="utf-8") as f:
            f.write(f"# run_id={run['run_id']}\n")
            f.write(f"# block={run['block']}\n")
            f.write(f"# label={run['label']}\n")
            f.write(f"# started_at={started_iso}\n")
            f.write(f"# etoh_ppm={run['etoh_ppm']},ace_ppm={run['ace_ppm']},ipa_ppm={run['ipa_ppm']}\n")
            f.write(f"# inj_etoh_uL={run['etoh_uL']:.2f},inj_ace_uL={run['ace_uL']:.2f},inj_ipa_uL={run['ipa_uL']:.2f},inj_h2o_uL={run['h2o_uL']:.2f}\n")
            f.write("# purities: etoh=0.965,ace=0.995,ipa=0.999,stock=1:10,V_net_L=2.85,T_ref_C=30.0\n")

            writer = csv.writer(f)
            writer.writerow(CSV_HEADER)

            while True:
                elapsed = time.monotonic() - t_start
                if elapsed >= TOTAL_DUR_S:
                    break

                if elapsed < DUR_BASELINE_S:
                    stage = "BASELINE"
                elif elapsed < DUR_BASELINE_S + DUR_INJECT_S:
                    stage = "INJECT_MIX"
                    if not injected_prompted:
                        injected_prompted = True
                        print("\n" + "!" * 78)
                        print(f">>> JETZT INJIZIEREN (60 s Mischphase):  {format_dosing_instructions(run)}")
                        print("!" * 78)
                        beep(1200, 350, count=2)
                else:
                    stage = "MEASURE"
                    if not measure_sent:
                        measure_sent = True
                        send_cmd(ser, "MEASURE")
                        print("\n>>> Phase 3/3: MEASURE gestartet (300 s = 2 MQ-9-Zyklen) <<<")
                        beep(880, 200, count=1)

                raw = ser.readline().decode("utf-8", errors="ignore")
                vals = parse_esp_line(raw)
                if vals:
                    pc_now = datetime.now().isoformat(timespec="milliseconds")
                    writer.writerow([pc_now, f"{elapsed:.2f}", stage] + vals)
                    f.flush()
                    rows_written += 1

                    rem = max(0, int(TOTAL_DUR_S - elapsed))
                    print(
                        f"\r[{stage:10s} | {int(elapsed):3d}/{TOTAL_DUR_S}s | -{rem:3d}s] "
                        f"Ph={vals[2]:7s} | MQ2={vals[4]} MQ3={vals[5]} MQ9={vals[6]} "
                        f"MQ135={vals[7]} MQ138={vals[8]} | Vc5={vals[9]} T={vals[11]}C rH={vals[12]}%   ",
                        end="", flush=True,
                    )

    except KeyboardInterrupt:
        aborted = True
        print("\n\n!!! LAUF PER STRG+C ABGEBROCHEN !!!")
    finally:
        try:
            send_cmd(ser, "BURN_IN")
        except Exception:
            pass

    print()
    if aborted:
        abort_path = OUTPUT_DIR / f"{target_path.stem}_ABGEBROCHEN_{datetime.now().strftime('%H%M%S')}.csv"
        if temp_path.exists():
            temp_path.rename(abort_path)
        print(f"Unvollständige Datei abgelegt unter: {abort_path.name} (zählt NICHT als erledigt)")
        return False

    temp_path.rename(target_path)
    beep(1500, 250, count=3)
    print(f"FERTIG: {target_path} ({rows_written} Messzeilen gespeichert)")
    print("-> Jetzt Deckel öffnen, Filterpapier bei Bedarf wechseln und 3–5 min auslüften!\n")
    return True


def main():
    parser = argparse.ArgumentParser(description="Geführter e-Nose Messlogger (40er-Versuchsreihe)")
    parser.add_argument("--port", default=DEFAULT_PORT, help=f"Serieller Port (Standard: {DEFAULT_PORT})")
    parser.add_argument("--list", action="store_true", help="40er-Messplan inkl. Status anzeigen und beenden")
    parser.add_argument("--run", type=int, default=None, help="Gezielte Laufnummer (0 = Vortest, 1..40)")
    args = parser.parse_args()

    plan = build_plan()

    if args.list:
        print_plan(plan)
        return

    try:
        import serial
    except ImportError:
        print("FEHLER: 'pyserial' fehlt. Bitte installieren mit:  pip install pyserial")
        sys.exit(1)

    print(f"Verbinde mit {args.port} ({BAUDRATE} Baud)...")
    try:
        ser = serial.Serial(args.port, BAUDRATE, timeout=1.5)
    except serial.SerialException as exc:
        print(f"FEHLER beim Öffnen von {args.port}: {exc}")
        print("Tipp: Ist der Arduino IDE Serial Monitor noch offen? Bitte schließen und erneut starten.")
        sys.exit(1)

    time.sleep(2.5)  # ESP32 nach Port-Öffnen kurz stabilisieren lassen
    print("Verbunden.")

    try:
        if args.run is not None:
            if args.run == 0:
                run = get_pretest_run()
            elif 1 <= args.run <= 40:
                run = plan[args.run - 1]
            else:
                print("Ungültige Laufnummer (erlaubt: 0 für Vortest oder 1..40).")
                return
            if live_baseline_check(ser, run):
                execute_run(ser, run)
            return

        # Automatik-Modus: arbeitet nacheinander alle offenen Läufe ab
        while True:
            next_run = next((r for r in plan if not is_run_done(r)), None)
            if next_run is None:
                print("\nALLE 40 MESSLÄUFE SIND ERLEDIGT!")
                break

            done_cnt = sum(1 for r in plan if is_run_done(r))
            print(f"\nFortschritt: {done_cnt}/40 Läufen abgeschlossen.")
            if not live_baseline_check(ser, next_run):
                print("Session beendet. Beim nächsten Start geht es automatisch hier weiter.")
                break

            ok = execute_run(ser, next_run)
            if not ok:
                again = input("Abgebrochenen Lauf direkt wiederholen? [j/N]: ").strip().lower()
                if again != "j":
                    break
    finally:
        try:
            send_cmd(ser, "BURN_IN")
        except Exception:
            pass
        ser.close()
        print("Serielle Verbindung geschlossen.")


if __name__ == "__main__":
    main()
C:\Users\pauls\AppData\Local\Programs\Python\Python315\python.exe logger.py --run 0
