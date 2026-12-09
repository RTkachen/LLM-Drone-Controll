import csv
import datetime
import json
import os
import time
import requests

# ==============================================================================
# 1. KONFIGURACJA POŁĄCZENIA I KAMPANII
# ==============================================================================
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
LAPTOP_URL = "http://192.168.1.56:5000"
MODEL_NAME = "qwen3:8b"

NUM_TUNING_CYCLES = 10
TRIAL_SIM_TIMEOUT_SEC = 120.0   # limit czasu symulacji na 1 cykl (takeoff + lot)
TRIAL_WALL_TIMEOUT_SEC = 300.0  # limit czasu rzeczywistego (zabezpieczenie przy pauzie Gazebo)
OUTPUT_DIR = "kampanie_pid"

TRAJECTORY_CONFIG = {
    "radius_x": 10.0,
    "radius_y": 6.0,
    "altitude": 5.0,
    "z_amp": 2.0,
    "omega": 0.25,
    "takeoff_sec": 6.0,
    "duration_sec": 25.2,
}

# Dopasowane do karty 8 GB VRAM (~6.8 GB przy num_ctx=8192)
MODEL_OPTIONS = {
    "num_ctx": 8192,
    "num_predict": 4096,
    "temperature": 0.2,
    "top_p": 0.9,
    "top_k": 40,
    "repeat_penalty": 1.05,
    "num_gpu": 99,
    "seed": 42
}
KEEP_ALIVE = "30m"

# ==============================================================================
# 2. WSZYSTKIE 13 PARAMETRÓW PID (BEZ SZTUCZNYCH PROGÓW GÓRNYCH)
# ==============================================================================
# Słownik: nazwa_parametru -> precyzja zaokrąglenia (jedyny bezpiecznik: >= 0.0)
TUNABLE_PARAMS = {
    # Pętla zewnętrzna pozycji XY (wyjście: kąt [rad] -> SKALA UŁAMKOWA!)
    "kp_xy": 4, "ki_xy": 4, "kd_xy": 4,
    # Pętla zewnętrzna kursu Yaw (wyjście: prędkość kątowa [rad/s] -> SKALA ~0.5..5)
    "kp_yaw_angle": 3,
    # Tor wysokości Z (wyjście: obroty silników [rad/s] -> SKALA DZIESIĄTKI/SETKI)
    "kp_z": 2, "ki_z": 2, "kd_z": 2,
    # Pętla wewnętrzna orientacji Roll/Pitch (wyjście: [rad/s] -> SKALA DZIESIĄTKI/SETKI)
    "kp_rp": 2, "ki_rp": 2, "kd_rp": 2,
    # Pętla wewnętrzna prędkości kątowej Yaw (wyjście: [rad/s] -> SKALA DZIESIĄTKI/SETKI)
    "kp_yaw": 2, "ki_yaw": 2, "kd_yaw": 2,
}

KPI_FIELDS = [
    "iae_pos_m_s", "rmse_pos_m", "rmse_xy_m", "rmse_z_m",
    "iae_yaw_rad_s", "max_err_yaw_rad",
    "threshold_violation_pct", "overshoot_excess_m_s",
    "max_err_pos_m", "max_err_xy_m", "max_err_z_m",
    "control_tv_rad_s_per_s", "motor_saturation_pct",
    "completion_pct", "crashed", "crash_time_sec", "crash_reason",
]

# ==============================================================================
# 3. SCHEMATY JSON (DECYSJA CYKLU + PODSUMOWANIE PO 10. CYKLU)
# ==============================================================================
PARAM_SCHEMA_PROPS = {name: {"type": "number"} for name in TUNABLE_PARAMS}

DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "analiza_kpi_osobno": {"type": "string"},
        "wnioski_z_historii": {"type": "string"},
        "plan_korekty": {"type": "string"},
        "najlepszy_cykl_dotychczas": {"type": "integer"},
        "baza_cykl_nr": {"type": "integer"},
        "nowe_nastawy": {
            "type": "object",
            "properties": PARAM_SCHEMA_PROPS,
            "required": list(TUNABLE_PARAMS.keys()),
        },
    },
    "required": [
        "analiza_kpi_osobno", "wnioski_z_historii", "plan_korekty",
        "najlepszy_cykl_dotychczas", "baza_cykl_nr", "nowe_nastawy"
    ]
}

FINAL_SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {
        "najlepszy_cykl_koncowy": {"type": "integer"},
        "uzasadnienie_wyboru": {"type": "string"},
        "podsumowanie_kampanii": {"type": "string"},
    },
    "required": ["najlepszy_cykl_koncowy", "uzasadnienie_wyboru", "podsumowanie_kampanii"]
}

# Przypominajka doklejana na końcu wiadomości każdego cyklu
REMINDER_JSON = {
    "skale_uwaga": "kp_xy/ki_xy/kd_xy to ułamki (wyjście [rad]), a kp_z/kp_rp/kp_yaw to dziesiątki/setki (wyjście [rad/s]).",
    "uwaga_diagnostyczna": "Na szybkiej trajektorii 4.2 m/s duże rmse_xy i overshoot_excess najczęściej wynikają ze ZBYT SŁABEGO kp_xy (opóźnienie nadążania), nie z przeregulowania! Porównuj control_tv względem Cyklu 0.",
    "zasady": [
        "W 'nowe_nastawy' podaj BEZPOŚREDNIO pełne docelowe wartości >= 0.0. Niezmieniane przepisz z 'baza_cykl_nr'.",
        "Zmieniaj 1-3 powiązane parametry na cykl. Przy crash lub pogorszeniu cofnij 'baza_cykl_nr' do najlepszego cyklu.",
        "WAŻNE: Myśl zwięźle (krótkie punkty, max ~350 słów), aby zawsze wystarczyło tokenów na pełny JSON!"
    ]
}

# ==============================================================================
# 4. PROMPT WSTĘPNY (MODEL SDF + KASKADA WEW/ZEW + SKALE + JEDNOLITE KPI)
# ==============================================================================
SYSTEM_PROMPT = """Jesteś inżynierem automatyki prowadzącym 10-cyklową kampanię strojenia kaskadowego regulatora PID drona X3 (ROS 2 / Gazebo, pętla 50 Hz).

1. MODEL FIZYCZNY OBIEKTU (x3.sdf)
- Quadrotor w układzie X, osie ROS 2 FLU (+X przód, +Y lewo, +Z góra), włączony wpływ powietrza (enable_wind=true).
- Masa całkowita: 1.52 kg (kadłub 1.50 kg + 4 wirniki po 0.005 kg); obrys 0.47x0.47x0.11 m; promień śmigła 0.10 m.
- Momenty bezwładności (ASYMETRIA!): Ixx=0.0348 kg*m^2 (Roll - najszybszy), Iyy=0.0700 kg*m^2 (Pitch - ponad 2x cięższy niż Roll), Izz=0.0977 kg*m^2 (Yaw - największa bezwładność).
- Położenie wirników (lekka niesymetria przód/tył): przód (+0.13, +/-0.22 m), tył (-0.13, +/-0.20 m).
- Napęd: ciąg zawisu base_throttle=660.4 rad/s (z kompensacją przechyłu 1/(cos(roll)*cos(pitch))), zakres silników [0, 800] rad/s (zapas ok. 140 rad/s ponad zawis). Mikser X ma desaturację z priorytetem orientacji.

2. ARCHITEKTURA KASKADOWA: PĘTLA ZEWNĘTRZNA vs WEWNĘTRZNA (KLUCZOWE RÓŻNICE SKAL!)
Układ składa się z dwóch warstw o zupełnie innych jednostkach wyjścia i rzędach wielkości wzmocnień:
A) PĘTLA ZEWNĘTRZNA (nadrzędna - steruje pozycją i kursem, generuje wartości zadane dla pętli wewnętrznej):
   - Tor XY (kp_xy, ki_xy, kd_xy): wejście = błąd pozycji [m] -> wyjście = zadany kąt przechyłu Roll/Pitch [rad] (twardy limit max_tilt=+/-0.35 rad ~20 deg, i_limit=0.10), po obrocie R_z(-yaw).
     UWAGA KRYTYCZNA: wzmocnienia k_xy są o ~1000x MNIEJSZE (ułamki rzędu 0.05..0.5) niż pozostałe regulatory! Błąd 1 m * 0.12 = 0.12 rad (~7 deg). Zbyt duże kp_xy natychmiast nasyca max_tilt i powoduje oscylacje/crash.
   - Tor kąta Yaw (kp_yaw_angle): regulator P; wejście = wrap_to_pi(yaw_d - yaw) [rad] -> wyjście = zadana prędkość obrotu target_yaw_rate [rad/s] (limit +/-1.5 rad/s). Skala rzędu ~0.5..5.0.
B) PĘTLA WEWNĘTRZNA (podrzędna - szybka, stabilizuje orientację i zasila bezpośrednio Mikser X w [rad/s] silników):
   - Tor Roll/Pitch (kp_rp, ki_rp, kd_rp): wejście = błąd kąta [rad] -> wyjście = moment obrotowy silników [rad/s] (out_limit=140, i_limit=30). Skala: dziesiątki/setki.
   - Tor prędkości Yaw (kp_yaw, ki_yaw, kd_yaw): wejście = błąd prędkości kątowej [rad/s] -> wyjście = moment Yaw [rad/s] (out_limit=80, i_limit=20). Skala: dziesiątki/setki.
C) TOR WYSOKOŚCI Z (bezpośrednio do Miksera X):
   - pid_z (kp_z, ki_z, kd_z): wejście = błąd wysokości [m] -> wyjście = korekta ciągu [rad/s] (out_limit=120, i_limit=40). Skala: dziesiątki/setki.
Zasada kaskady: pętla wewnętrzna (rp, yaw) musi być szybka i wytłumiona, aby poprawnie wykonywać polecenia pętli zewnętrznej (xy, yaw_angle).

3. TRAJEKTORIA TESTOWA (Lissajous 3D 1:2:3, bez feedforwardu)
- x=10*sin(0.25t), y=6*sin(0.50t), z=5+2*sin(0.75t), czas T=25.2 s, zasięg 20x12x4 m (Z: 3..7 m), Vmax ~4.2 m/s, dziób patrzy stycznie (atan2(vy,vx)).

4. PARAMETRY PID (13 zmiennych, wszystkie >= 0.0)
Konwencja: PARAMETR | Warstwa/Tor | Rola | Za niski -> | Za wysoki ->
- kp_xy | Zewn. XY | Sztywność toru poziomego [rad/m] | Duże rmse_xy, opóźnienie | Przeregulowanie, nasycenie max_tilt, oscylacje
- ki_xy | Zewn. XY | Kasowanie stałego dryfu XY | Stały uchyb poziomy | Pływanie i opóźnienie fazy na łukach (często najlepiej 0 lub b. małe)
- kd_xy | Zewn. XY | Hamowanie przed zakrętem | Wysokie max_err_xy, bujanie | Nerwowe przechyły, skok control_tv
- kp_yaw_angle | Zewn. Yaw | Szybkość kierowania dziobu [1/s] | Wysokie iae_yaw, spóźniony dziób | Przeregulowanie obrotu, skok control_tv
- kp_z | Tor Z | Sztywność wysokości [rad/s na m] | Wysokie rmse_z/max_err_z | Oscylacje Z, saturacja silników (>=795)
- ki_z | Tor Z | Kompensacja błędu ciągu zawisu | Stały offset wysokości | Powolne bujanie pionowe
- kd_z | Tor Z | Tłumienie wznoszenia/nurkowania | Przestrzeliwanie szczytów Z | Bardzo silny wzrost control_tv (4 silniki naraz)
- kp_rp | Wewn. R/P | Sztywność trzymania zadanego kąta | Wolna reakcja na pętlę XY (opóźnienie) | Drgania kadłuba (szybciej w Roll przez małe Ixx), wysoki TV
- ki_rp | Wewn. R/P | Kasowanie asymetrii momentów | Lekki przechył resztkowy | Bujanie kątowe, opóźnienie fazy
- kd_rp | Wewn. R/P | Tłumienie prędkości kątowej R/P | Oscylacje przy zmianie kąta | Silne szarpnięcia silników (wysoki control_tv)
- kp_yaw | Wewn. YawRate | Reakcja momentu na prędkość Yaw | Dziób ociężały (duże Izz=0.0977) | Drgania w osi Yaw, wzrost control_tv
- ki_yaw | Wewn. YawRate | Kasowanie stałego błędu prędkości Yaw | Błąd ustalony prędkości obrotu | Opóźnienie i przeregulowanie obrotu
- kd_yaw | Wewn. YawRate | Tłumienie szarpnięć Yaw | Lekkie drgania na końcu skrętu | Wzmacnianie szumu, wzrost control_tv

5. KATALOG KPI (JEDNOLITA KONWENCJA)
Konwencja: KLUCZ [jedn.] | Co mierzy | Cel i progi | Powiązane tory
1. iae_pos_m_s [m*s] | Całka błędu odległości 3D w 25.2 s | Cel: -> 0 (dobrze < 8.0, b. dobrze < 4.0) | XY, Z, R/P
2. rmse_pos_m [m] | Pierwiastek błędu śr.-kw. 3D | Cel: < 0.25 m (b. dobrze < 0.15 m) | XY, Z, R/P
3. rmse_xy_m [m] | RMSE poziomy (X i Y łącznie) | Cel: < 0.20 m (b. dobrze < 0.12 m) | XY, R/P
4. rmse_z_m [m] | RMSE pionowy (oś Z) | Cel: < 0.12 m (b. dobrze < 0.08 m) | Z
5. iae_yaw_rad_s [rad*s] | Całka błędu patrzenia dziobu | Cel: < 3.0 (b. dobrze < 1.5) | YawAngle, YawRate
6. max_err_yaw_rad [rad] | Największy błąd kursu (1 rad=57.3 deg) | Cel: < 0.20 rad, alarm > 0.45 rad | YawAngle, YawRate
7. threshold_violation_pct [%] | % czasu poza korytarzem (+/-0.25m XY, +/-0.20m Z) | Cel: -> 0% (dobrze < 20%, b. dobrze < 5%) | XY, Z
8. overshoot_excess_m_s [m*s] | Całka nadwyżki błędu poza korytarzem (UWAGA: rośnie zarówno przy opóźnieniu nadążania za szybką trajektorią 4.2 m/s, jak i przy przeregulowaniu!) | Cel: -> 0.0 | kp_xy, kd_xy, kp_z
9. max_err_pos_m [m] | Najgorszy chwilowy błąd 3D | Cel: < 0.50 m (b. dobrze < 0.30 m) | wszystkie
10. max_err_xy_m [m] | Najgorsze wybicie poziome | Cel: < 0.45 m (b. dobrze < 0.25 m) | XY, R/P
11. max_err_z_m [m] | Najgorsze odchylenie wysokości | Cel: < 0.25 m (b. dobrze < 0.15 m) | Z
12. control_tv_rad_s_per_s [(rad/s)/s] | Suma skoków prędkości 4 silników/s (na agresywnej trajektorii 4.2 m/s oceniane WZGLĘDEM Cyklu 0) | Cel: nie pogarszać gwałtownie względem Cyklu 0 (alarm drgań > 2x baseline lub gwałtowny skok z saturacją) | kd_*, kp_rp, kp_yaw
13. motor_saturation_pct [%] | % czasu z silnikiem >= 795 rad/s | Cel: 0.0% (ok < 2%, alarm > 5%) | kp_z, kp_xy, kp_rp
14. crashed [bool] (+ completion_pct, crash_time_sec, crash_reason) | Wyłącznie faktyczna wywrotka drona (przechył > 80 deg). Przy crashed=true pozostałe KPI pochodzą z fragmentu lotu przed wywrotką (completion_pct mówi, ile % trasy przeleciał) — użyj tych danych do diagnozy, co wywołało niestabilność, a w polu baza_cykl_nr cofnij się do stabilnego cyklu i złagodź wadliwe nastawy!

6. ZASADY KAMPANII
- Nie dostajesz jednej oceny punktowej — ważysz samodzielnie kompromis dokładności (XY, Z, Yaw, korytarz) i kultury pracy (TV, saturacja, stabilność).
- Podajesz bezpośrednio docelowe nieujemne wartości wszystkich 13 nastaw. Zmieniaj świadomie 1-3 powiązane parametry na cykl, stawiając i weryfikując hipotezę na liczbach. Pisz konkretnie po polsku."""


# ==============================================================================
# 5. WALIDACJA NASTAW I TRWAŁY ZAPIS WSZYSTKICH CYKLI (JSON + CSV + YAML)
# ==============================================================================
def extract_target_params(base_params: dict, llm_json: dict) -> dict:
    """Odczytuje bezpośrednie wartości wszystkich 13 nastaw (jedyny bezpiecznik: >= 0.0)."""
    proposed = llm_json.get("nowe_nastawy", {})
    next_params = {}
    for name, precision in TUNABLE_PARAMS.items():
        raw_val = proposed.get(name, base_params[name])
        val = max(0.0, float(raw_val))
        next_params[name] = round(val, precision)
    return next_params


def clean_json_response(raw_text: str) -> dict:
    text = raw_text.strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[-1].strip()
    if text.startswith("```json"):
        text = text[7:]
    if text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1:
        text = text[start:end + 1]
    return json.loads(text)


def save_ros2_yaml(filepath: str, full_params: dict, comment_header: str = ""):
    lines = []
    if comment_header:
        for line in comment_header.splitlines():
            lines.append(f"# {line}")
    lines.append("regulator_node:")
    lines.append("  ros__parameters:")
    for k, v in full_params.items():
        lines.append(f"    {k}: {v}")
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def save_history_csv(filepath: str, records: list):
    """Zapisuje WSZYSTKIE cykle (0..N): wszystkie 13 nastaw PID + wszystkie KPI."""
    param_names = list(TUNABLE_PARAMS.keys())
    fieldnames = ["cykl", "baza_cykl_nr"] + param_names + KPI_FIELDS
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            row = {
                "cykl": r["trial_id"],
                "baza_cykl_nr": r.get("base_trial_id", ""),
            }
            for p in param_names:
                row[p] = r["pid_params"].get(p, "")
            k = r["kpi"]
            for kf in KPI_FIELDS:
                row[kf] = k.get(kf, "")
            writer.writerow(row)


# ==============================================================================
# 6. KOMUNIKACJA Z MOST_AI (LAPTOP) I OLLAMA (PC)
# ==============================================================================
def fetch_all_pid_params() -> dict:
    res = requests.get(f"{LAPTOP_URL}/params", timeout=5)
    res.raise_for_status()
    return res.json()


def set_pid_params_on_laptop(params: dict):
    res = requests.post(f"{LAPTOP_URL}/set_params", json=params, timeout=5)
    res.raise_for_status()


def run_single_trial(trial_id: int, pid_params: dict, reset_state: bool = False) -> dict:
    print(f"\n>>> [CYKL #{trial_id}] Start trajektorii | PID: {pid_params}")
    payload = {
        "trial_id": trial_id,
        "pid_params": pid_params,
        "trajectory": TRAJECTORY_CONFIG,
        "reset_state": reset_state,
    }
    res = requests.post(f"{LAPTOP_URL}/run_trial", json=payload, timeout=10)
    res.raise_for_status()

    wall_t0 = time.time()
    last_print = 0.0
    while True:
        time.sleep(1.0)
        poll = requests.get(f"{LAPTOP_URL}/trial_result", timeout=5)
        poll.raise_for_status()
        state = poll.json()

        if state.get("status") == "finished" and state.get("kpi_report") is not None:
            return state["kpi_report"]

        elapsed_sim = float(state.get("elapsed_sim_sec", 0.0))
        elapsed_wall = time.time() - wall_t0

        if elapsed_wall - last_print >= 5.0:
            pos = state.get("position", {})
            print(
                f"    ... [t_sim={elapsed_sim:5.1f}s | wall={elapsed_wall:4.0f}s] "
                f"faza={state.get('phase')} | pos=({pos.get('x')}, {pos.get('y')}, {pos.get('z')})"
            )
            last_print = elapsed_wall

        if elapsed_sim > TRIAL_SIM_TIMEOUT_SEC or elapsed_wall > TRIAL_WALL_TIMEOUT_SEC:
            requests.post(f"{LAPTOP_URL}/stop", timeout=5)
            raise TimeoutError(
                f"Cykl #{trial_id} przekroczył limit (t_sim={elapsed_sim:.1f}s, wall={elapsed_wall:.0f}s)."
            )


def compact_history_for_llm(records: list) -> str:
    """Zwarta tabela CSV historii (oszczędza ~60% tokenów względem powtarzanych kluczy JSON)."""
    param_cols = list(TUNABLE_PARAMS.keys())
    header = ["cykl", "baza"] + param_cols + KPI_FIELDS
    lines = [",".join(header)]
    for r in records:
        k = r["kpi"]
        vals = (
            [str(r["trial_id"]), str(r.get("base_trial_id", "-"))]
            + [str(r["pid_params"].get(p, "")) for p in param_cols]
            + [str(k.get(kf, "")) for kf in KPI_FIELDS]
        )
        lines.append(",".join(vals))
    return "\n".join(lines)


def call_ollama_structured(user_payload_dict: dict, schema: dict, max_retries: int = 3) -> tuple:
    last_error = None
    for attempt in range(1, max_retries + 1):
        # W 1. i 2. próbie pełne myślenie; w 3. (ratunkowej) bez think, żeby nie stracić kampanii
        use_think = (attempt < max_retries)
        req_payload = dict(user_payload_dict)
        if attempt > 1:
            req_payload["uwaga_ponowienie"] = (
                "Poprzednia odpowiedź została ucięta przed końcem JSON! "
                "Skróć wewnętrzne rozumowanie o połowę i napisz zwięzłe pola tekstowe."
            )

        payload = {
            "model": MODEL_NAME,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(req_payload, ensure_ascii=False, separators=(",", ":"))},
            ],
            "stream": False,
            "think": use_think,
            "options": MODEL_OPTIONS,
            "keep_alive": KEEP_ALIVE,
            "format": schema,
        }

        try:
            response = requests.post(OLLAMA_URL, json=payload, timeout=240)
            response.raise_for_status()
            data = response.json()
            msg = data.get("message", {})
            raw_thinking = msg.get("thinking", "")
            raw_content = msg.get("content", "")

            if not raw_content.strip():
                raise ValueError(f"Pusty JSON (done_reason={data.get('done_reason')})")

            parsed = clean_json_response(raw_content)
            return parsed, raw_thinking, data

        except (json.JSONDecodeError, ValueError) as exc:
            last_error = exc
            p_tok = data.get("prompt_eval_count", "?") if "data" in locals() else "?"
            e_tok = data.get("eval_count", "?") if "data" in locals() else "?"
            done = data.get("done_reason", "?") if "data" in locals() else "?"
            print(
                f" -> [OSTRZEŻENIE LLM próba {attempt}/{max_retries}]: {exc} "
                f"(prompt={p_tok}, eval={e_tok}, done={done}, think={use_think}) — ponawiam..."
            )

    raise RuntimeError(f"Nie udało się uzyskać poprawnego JSON-a po {max_retries} próbach: {last_error}")


def ask_llm_for_cycle(records: list, cycle_num: int, total_cycles: int) -> tuple:
    user_payload = {
        "etap": f"Przygotowanie nastaw na cykl {cycle_num} z {total_cycles}",
        "dostepne_cykle": [r["trial_id"] for r in records],
        "historia": compact_history_for_llm(records),
        "przypomnienie": REMINDER_JSON,
    }
    return call_ollama_structured(user_payload, DECISION_SCHEMA)


def ask_llm_final_summary(records: list) -> tuple:
    user_payload = {
        "etap": "KONIEC KAMPANII — wybierz najlepszy cykl ze WSZYSTKICH (0..10) i podsumuj wnioski.",
        "dostepne_cykle": [r["trial_id"] for r in records],
        "historia": compact_history_for_llm(records),
        "przypomnienie": {
            "zadanie": "Wskaż 'najlepszy_cykl_koncowy' (crashed=false), uzasadnij liczbami KPI i podsumuj zależności fizyczne."
        }
    }
    return call_ollama_structured(user_payload, FINAL_SUMMARY_SCHEMA)


def print_kpi_line(trial_id: int, kpi: dict):
    print(
        f"<<< [KPI #{trial_id}] "
        f"RMSE_XY={kpi['rmse_xy_m']:.4f}m | RMSE_Z={kpi['rmse_z_m']:.4f}m | "
        f"IAE_3D={kpi['iae_pos_m_s']:.2f} | IAE_Yaw={kpi['iae_yaw_rad_s']:.3f} | "
        f"PozaKor={kpi['threshold_violation_pct']:.1f}% | MaxXY={kpi['max_err_xy_m']:.3f}m | "
        f"TV={kpi['control_tv_rad_s_per_s']:.1f} | Sat={kpi['motor_saturation_pct']:.1f}% | "
        f"Crash={kpi['crashed']}"
    )


def print_token_diag(diag_data: dict):
    p_tok = diag_data.get("prompt_eval_count", 0)
    e_tok = diag_data.get("eval_count", 0)
    total_tok = p_tok + e_tok
    ctx = MODEL_OPTIONS["num_ctx"]
    tok_s = e_tok / max(1e-9, diag_data.get("eval_duration", 1) / 1e9)
    print(
        f"[DIAG LLM]: wejście={p_tok} tok + wyjście={e_tok} tok = {total_tok}/{ctx} "
        f"({100.0 * total_tok / ctx:.1f}% kontekstu) | {tok_s:.1f} tok/s | done={diag_data.get('done_reason')}"
    )


def save_campaign_json(filepath: str, records: list, best_id: int, final_summary=None):
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump({
            "model": MODEL_NAME,
            "think_enabled": True,
            "num_ctx": MODEL_OPTIONS["num_ctx"],
            "trajectory": TRAJECTORY_CONFIG,
            "ai_selected_best_trial_id": best_id,
            "final_summary": final_summary,
            "records": records,
        }, f, indent=2, ensure_ascii=False)

def wait_for_bridge(timeout_sec: float = 60.0):
    """Czeka, aż most_ai na laptopie znów odpowie po restarcie Gazebo i kampania.launch.py."""
    print("Oczekiwanie na gotowość most_ai...")
    t0 = time.time()
    while time.time() - t0 < timeout_sec:
        try:
            r = requests.get(f"{LAPTOP_URL}/state", timeout=2)
            if r.status_code == 200:
                print("Most AI gotowy.")
                return
        except requests.exceptions.RequestException:
            pass
        time.sleep(1.0)
    raise TimeoutError("Most AI nie odpowiedział po restarcie.")

def auto_recover_drone_on_laptop() -> bool:
    """Prosi most_ai o automatyczne postawienie drona w Gazebo (bez resetu /clock)."""
    print(" -> [AUTO-RECOVERY] Automatyczne stawianie drona do pionu w Gazebo...")
    try:
        res = requests.post(f"{LAPTOP_URL}/recover", timeout=20)
        data = res.json()
        if res.status_code == 200 and data.get("status") == "ok":
            print(f" -> [AUTO-RECOVERY] OK ({data.get('service')}, encja={data.get('entity')}). Kontynuuję kampanię!")
            return True
        print(f" -> [AUTO-RECOVERY BŁĄD]: {data}")
        return False
    except requests.exceptions.RequestException as e:
        print(f" -> [AUTO-RECOVERY BŁĄD SIECI]: {e}")
        return False


if __name__ == "__main__":
    main()
# ==============================================================================
# 7. GŁÓWNA PĘTLA KAMPANII (CYKL 0 BASELINE + 10 CYKLI + PODSUMOWANIE)
# ==============================================================================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = os.path.join(OUTPUT_DIR, f"kampania_{ts}.json")
    csv_path = os.path.join(OUTPUT_DIR, f"historia_{ts}.csv")
    yaml_path = os.path.join(OUTPUT_DIR, f"wybrane_nastawy_{ts}.yaml")

    print(f"=== KAMPANIA STROJENIA PID — 13 PARAMETRÓW ({MODEL_NAME}, ctx={MODEL_OPTIONS['num_ctx']}, think=True) ===")
    all_initial_params = fetch_all_pid_params()
    initial_tunable = {k: float(all_initial_params[k]) for k in TUNABLE_PARAMS}
    print(f"Początkowe nastawy (13 param.): {initial_tunable}")

    records = []

    # ---------------- CYKL 0: BASELINE ----------------
    baseline_kpi = run_single_trial(0, initial_tunable, reset_state=False)
    records.append({
        "trial_id": 0,
        "base_trial_id": None,
        "pid_params": initial_tunable,
        "kpi": baseline_kpi,
        "llm_decision": None,
        "raw_thinking": None,
    })
    print_kpi_line(0, baseline_kpi)
    save_campaign_json(json_path, records, 0)
    save_history_csv(csv_path, records)

    need_reset = bool(baseline_kpi.get("crashed", False))
    ai_best_trial_id = 0

    # ---------------- CYKLE 1..10 ----------------
    for cycle in range(1, NUM_TUNING_CYCLES + 1):
        if need_reset:
            print("\n!!! Poprzedni cykl zakończył się wywrotką — dane z lotu przed wywrotką trafiają teraz do AI.")
            if not auto_recover_drone_on_laptop():
                print("Nie udało się automatycznie postawić drona — wykonaj reset ręcznie i zrestartuj kampania.launch.py.")
                input("Gdy gotowe, wciśnij ENTER...")
                wait_for_bridge()

        print(f"\n================ CYKL {cycle}/{NUM_TUNING_CYCLES} (MYŚLENIE AI...) ================")
        llm_decision, raw_thinking, diag_data = ask_llm_for_cycle(records, cycle, NUM_TUNING_CYCLES)
        print_token_diag(diag_data)

        if raw_thinking:
            preview = raw_thinking.strip()
            print(f"[WEWNĘTRZNE MYŚLENIE ({len(preview)} znaków)]:")
            print(preview[:700] + ("...\n(pełna treść zapisana w JSON)" if len(preview) > 700 else ""))

        print(f"\n[ANALIZA KPI]:  {llm_decision['analiza_kpi_osobno']}")
        print(f"[WNIOSKI]:      {llm_decision['wnioski_z_historii']}")
        print(f"[PLAN KOREKTY]: {llm_decision['plan_korekty']}")

        valid_ids = {r["trial_id"]: r for r in records}
        req_best = int(llm_decision.get("najlepszy_cykl_dotychczas", ai_best_trial_id))
        if req_best in valid_ids and not valid_ids[req_best]["kpi"].get("crashed", False):
            ai_best_trial_id = req_best

        base_id = int(llm_decision.get("baza_cykl_nr", records[-1]["trial_id"]))
        if base_id not in valid_ids or valid_ids[base_id]["kpi"].get("crashed", False):
            base_id = ai_best_trial_id

        base_params = valid_ids[base_id]["pid_params"]
        next_params = extract_target_params(base_params, llm_decision)

        changes_str = ", ".join(
            f"{k}: {base_params[k]} -> {next_params[k]}"
            for k in TUNABLE_PARAMS
            if abs(next_params[k] - base_params[k]) > 1e-9
        ) or "brak zmian"
        print(f"[BAZA=Cykl #{base_id} | Najlepszy wg AI=Cykl #{ai_best_trial_id}] Zmiany: {changes_str}")

        kpi = run_single_trial(cycle, next_params, reset_state=need_reset)
        need_reset = bool(kpi.get("crashed", False))

        records.append({
            "trial_id": cycle,
            "base_trial_id": base_id,
            "pid_params": next_params,
            "kpi": kpi,
            "llm_decision": llm_decision,
            "raw_thinking": raw_thinking,
        })
        print_kpi_line(cycle, kpi)

        save_campaign_json(json_path, records, ai_best_trial_id)
        save_history_csv(csv_path, records)

    # ---------------- KOŃCOWA OCENA PO CYKLU 10 ----------------
    print("\n================ KOŃCOWA ANALIZA WSZYSTKICH CYKLI (0..10) ================")
    final_summary, final_thinking, final_diag = ask_llm_final_summary(records)
    print_token_diag(final_diag)

    valid_ids = {r["trial_id"]: r for r in records}
    chosen_id = int(final_summary.get("najlepszy_cykl_koncowy", ai_best_trial_id))
    if chosen_id in valid_ids and not valid_ids[chosen_id]["kpi"].get("crashed", False):
        ai_best_trial_id = chosen_id

    print(f"[WYBRANY CYKL]: #{ai_best_trial_id}")
    print(f"[UZASADNIENIE]: {final_summary['uzasadnienie_wyboru']}")
    print(f"[PODSUMOWANIE]: {final_summary['podsumowanie_kampanii']}")

    save_campaign_json(
        json_path,
        records,
        ai_best_trial_id,
        final_summary={"decision": final_summary, "raw_thinking": final_thinking},
    )

    # ---------------- TABELA PODSUMOWUJĄCA I ZAPIS YAML ----------------
    print("\n==================== TABELA KAMPANII (WSZYSTKIE CYKLE) ====================")
    print(f"{'Cykl':>4} | {'RMSE_XY':>7} | {'RMSE_Z':>6} | {'IAE_Yaw':>7} | {'PozaKor%':>8} | {'MaxXY':>6} | {'TV':>6} | {'Sat%':>5} | {'Crash'}")
    print("-" * 82)
    for r in records:
        k = r["kpi"]
        mark = "*" if r["trial_id"] == ai_best_trial_id else " "
        print(
            f"{mark}{r['trial_id']:>3} | {k['rmse_xy_m']:>7.4f} | {k['rmse_z_m']:>6.4f} | "
            f"{k['iae_yaw_rad_s']:>7.3f} | {k['threshold_violation_pct']:>7.2f}% | "
            f"{k['max_err_xy_m']:>6.3f} | {k['control_tv_rad_s_per_s']:>6.1f} | "
            f"{k['motor_saturation_pct']:>4.1f}% | {k['crashed']}"
        )

    best_rec = valid_ids[ai_best_trial_id]
    final_full_params = dict(all_initial_params)
    final_full_params.update(best_rec["pid_params"])

    save_ros2_yaml(
        yaml_path,
        final_full_params,
        comment_header=(
            f"Wygenerowano z kampanii PID ({ts}), model={MODEL_NAME}\n"
            f"Wybrany cykl: #{ai_best_trial_id} | RMSE_XY={best_rec['kpi']['rmse_xy_m']}m | "
            f"RMSE_Z={best_rec['kpi']['rmse_z_m']}m | IAE_Yaw={best_rec['kpi']['iae_yaw_rad_s']}"
        )
    )

    set_pid_params_on_laptop(best_rec["pid_params"])
    print(f"\nWgrano do /regulator_node nastawy z cyklu #{ai_best_trial_id}: {best_rec['pid_params']}")
    print("Zapisane pliki kampanii:")
    print(f"  - Pełny log wszystkich 11 cykli + myślenie (JSON): {os.path.abspath(json_path)}")
    print(f"  - Tabela wszystkich 11 ciągów nastaw i KPI (CSV):  {os.path.abspath(csv_path)}")
    print(f"  - Zwycięskie parametry ROS 2 (YAML):               {os.path.abspath(yaml_path)}")

